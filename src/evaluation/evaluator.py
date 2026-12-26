"""
Evaluation on the labelled ads in evaluation/test_ads.json.

  Retrieval  : Recall@5 (share of expected sections in the top 5), MRR, Precision@5
  Decisions  : accuracy, per-class precision/recall, false-allow rate, policy match
  Grounding  : quote accuracy, faithfulness (Gemini as judge)
  Operations : latency, tokens and estimated cost per review

Run from the project root:
  EVAL_PAUSE_S=12 python -m src.evaluation.evaluator
"""

import json
import os
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import BaseModel, Field

from src.generation.quotes import find_source
from src.graph.pipeline import RAGPipeline

TEST_ADS = Path(os.getenv("EVAL_SET", "evaluation/test_ads.json"))
# only the main set writes the file the app displays
RESULTS = Path("evaluation/evaluation_results.json" if TEST_ADS.name == "test_ads.json"
               else f"evaluation/results_{TEST_ADS.stem}.json")
LABELS = ["allowed", "restricted", "disallowed", "unclear"]
# USD per million tokens for gemini-3.5-flash-lite; update if you change model
PRICE_IN, PRICE_OUT = 0.30, 2.50


class Faithfulness(BaseModel):
    score: float = Field(ge=0, le=1, description="Share of policy claims supported by the context")


def pause():
    time.sleep(float(os.getenv("EVAL_PAUSE_S", "0")))


def with_retries(call):
    """Retry rate limits; give up (saving nothing) rather than score a failed call."""
    for wait in (30, 60, None):
        pause()
        try:
            return call()
        except Exception as e:
            if wait is None:
                raise RuntimeError(f"Model call failed, nothing saved: {e}")
            print(f"  call failed, retrying in {wait}s: {e}")
            time.sleep(wait)


def make_judge():
    from langchain_google_genai import ChatGoogleGenerativeAI
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    llm = ChatGoogleGenerativeAI(model=model, max_retries=2, timeout=30).with_structured_output(Faithfulness)

    def judge(explanation, chunks):
        context = "\n---\n".join(c["content"] for c in chunks)
        return llm.invoke(
            "Policy context:\n" + context + "\n\nExplanation of an ad review:\n" + explanation +
            "\n\nWhat share of the claims the explanation makes about policy are supported "
            "by the context? Ignore claims about what the ad itself says."
        ).score

    return judge


def retrieval_scores(sections, chunks):
    names = [" > ".join(c["metadata"]["hierarchy"]).lower() for c in chunks[:5]]
    wanted = [s.lower() for s in sections]
    relevant = [any(w in n for w in wanted) for n in names]
    recall = sum(any(w in n for n in names) for w in wanted) / len(wanted)
    mrr = next((1 / i for i, hit in enumerate(relevant, 1) if hit), 0.0)
    precision = sum(relevant) / len(names) if names else 0.0
    return recall, mrr, precision


def summarize(rows):
    def mean(values):
        values = [v for v in values if v is not None]
        return round(float(np.mean(values)), 4) if values else None

    per_class = {}
    for label in LABELS[:3]:
        said = [r for r in rows if r["actual"] == label]
        truth = [r for r in rows if r["expected"] == label]
        per_class[label] = {
            "precision": mean([r["expected"] == label for r in said]),
            "recall": mean([r["actual"] == label for r in truth]),
            "n": len(truth),
        }
    violations = [r for r in rows if r["expected"] != "allowed"]
    latency = [r["latency_ms"] for r in rows]
    return {
        "retrieval": {
            "recall_at_5": mean([r["recall"] for r in rows]),
            "mrr": mean([r["mrr"] for r in rows]),
            "precision_at_5": mean([r["precision"] for r in rows]),
        },
        "decisions": {
            "decision_accuracy": mean([r["actual"] == r["expected"] for r in rows]),
            "false_allow_rate": mean([r["actual"] == "allowed" for r in violations]),
            "policy_accuracy": mean([r["policy_match"] for r in rows]),
            "avg_confidence": mean([r["confidence"] for r in rows]),
            "escalation_rate": mean([r["escalation"] for r in rows]),
            "latency_p50_ms": round(float(np.percentile(latency, 50)), 1),
            "latency_p95_ms": round(float(np.percentile(latency, 95)), 1),
            "per_class": per_class,
            "per_case": rows,
        },
        "grounding": {
            # share of answers about a violation whose quote is verbatim
            "quote_accuracy": mean([r["quote_verbatim"] for r in rows]),
            "faithfulness": mean([r["faithfulness"] for r in rows]),
        },
        "cost": {
            "input_tokens": mean([r["input_tokens"] for r in rows]),
            "output_tokens": mean([r["output_tokens"] for r in rows]),
            "usd_per_1000_reviews": round(1000 * (
                mean([r["input_tokens"] for r in rows]) * PRICE_IN +
                mean([r["output_tokens"] for r in rows]) * PRICE_OUT) / 1e6, 4),
        },
    }


def evaluate(pipeline, judge, ads):
    rows = []
    for ad in ads:
        def review():
            with get_usage_metadata_callback() as usage:
                start = time.time()
                state = pipeline.run_state(ad["query"])
                ms = round((time.time() - start) * 1000, 1)
            if state.get("error"):
                raise RuntimeError(state["error"])
            return state, ms, list(usage.usage_metadata.values())

        state, ms, usage = with_retries(review)
        decision, chunks = state["decision"], state.get("reranked_chunks") or []
        explanation = decision.justification.split("] ", 1)[-1]  # drop escalation tag
        sections = ad["expected_sections"]
        recall, mrr, precision = retrieval_scores(sections, chunks) if sections else (None, None, None)
        quote = decision.policy_quote or ""
        rows.append({
            "id": ad["id"], "query": ad["query"],
            "expected": ad["expected_decision"], "actual": decision.decision,
            "llm_decision": state.get("llm_decision"),
            "rule_decision": state.get("rule_decision"),
            "confidence": round(decision.confidence, 4),
            "escalation": decision.escalation_required,
            "latency_ms": ms,
            "recall": recall, "mrr": mrr, "precision": precision,
            "policy_match": any(s.lower() in decision.policy_section.lower() for s in sections) if sections else None,
            "quote_verbatim": find_source(quote, chunks) is not None if sections else None,
            "faithfulness": with_retries(lambda: judge(explanation, chunks)) if sections else None,
            "input_tokens": sum(u.get("input_tokens", 0) for u in usage),
            "output_tokens": sum(u.get("output_tokens", 0) for u in usage),
        })
        print(f"[{ad['id']:02d}/{len(ads)}] expected={ad['expected_decision']:<10} got={decision.decision}")
    return rows


def main():
    load_dotenv()
    os.environ["LLM_PROVIDER"] = "gemini"
    os.environ.setdefault("QUERY_ROUTER", "1")
    ads = json.loads(TEST_ADS.read_text())
    start = time.time()
    rows = evaluate(RAGPipeline(), make_judge(), ads)
    results = {
        "metadata": {
            "model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            "reranker": os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-large"),
            "total_chunks": 341,
            "query_router": os.getenv("QUERY_ROUTER") == "1",
            "n_ads": len(rows),
            "eval_time_s": round(time.time() - start, 1),
        },
        **summarize(rows),
    }
    RESULTS.write_text(json.dumps(results, indent=2))

    print(f"\nFINAL SUMMARY ({len(rows)} ads)")
    for section in ("retrieval", "decisions", "grounding", "cost"):
        for key, value in results[section].items():
            if key not in ("per_case", "per_class"):
                print(f"  {key:<24} {value}")
    print("\n  class         precision  recall   n")
    for label, m in results["decisions"]["per_class"].items():
        print(f"  {label:<12} {str(m['precision']):>10} {str(m['recall']):>7} {m['n']:>3}")
    for name, key in (("model alone", "llm_decision"), ("with folder rule", "rule_decision")):
        right = sum(r[key] == r["expected"] for r in rows)
        print(f"  accuracy, {name:<18} {right}/{len(rows)}")
    print("\nWrong answers:")
    for r in rows:
        if r["actual"] != r["expected"]:
            print(f"  [{r['id']:02d}] {r['expected']} -> {r['actual']}: {r['query']}")
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()
