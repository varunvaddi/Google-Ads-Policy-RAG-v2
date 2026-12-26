"""
Retrieval scores only. With QUERY_ROUTER=1 it makes one model call per ad.

Run from the project root:  python scripts/check_retrieval.py
"""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv()
os.environ["LLM_PROVIDER"] = "gemini"

from src.evaluation.evaluator import TEST_ADS, retrieval_scores
from src.graph.nodes import query_analyzer_node, retriever_node

results = []
for ad in json.loads(TEST_ADS.read_text()):
    if not ad["expected_sections"]:
        continue
    state = {"query": ad["query"], "retrieval_attempts": 0, "latency_ms": {}, "node_trace": []}
    if os.getenv("QUERY_ROUTER") == "1":
        time.sleep(float(os.getenv("EVAL_PAUSE_S", "5")))
    state.update(query_analyzer_node(state))
    chunks = retriever_node(state)["retrieved_chunks"]
    recall, mrr, precision = retrieval_scores(ad["expected_sections"], chunks)
    results.append((recall, mrr, precision, ad))

print("\nMissed:")
for recall, _, _, ad in results:
    if recall < 1:
        print(f"  [{ad['id']:02d}] {ad['query'][:60]}  (wanted {ad['expected_sections']})")
for i, name in enumerate(("Recall@5", "MRR", "Precision@5")):
    print(f"{name:<12} {sum(r[i] for r in results) / len(results):.3f}")
