# Google Ads Policy RAG — v2

Reviews ad copy against Google Ads policies and returns a verdict (allowed, restricted, disallowed or unclear) with the policy sections behind it.

**[Try the live app](https://ads-policy-rag-v2.streamlit.app/)** (the first load can take a few minutes)

[![Screenshot of the ad review app](docs/app.png)](https://ads-policy-rag-v2.streamlit.app/)

## Features
- Model-based query routing: Gemini names the likely policy sections before the search
- Hybrid retrieval: BGE-large embeddings + FAISS and BM25, merged with reciprocal rank fusion
- Cross-encoder reranking
- LangGraph pipeline with retrieval retry, validation and escalation to human review
- Live pipeline tracker in the Streamlit app
- Policy quotes marked as verbatim only when found in the retrieved text

## Two ways to run
| App | Model | Needs |
|---|---|---|
| `app.py` | Ollama llama3.2 (local) | `ollama pull llama3.2` |
| `app_cloud.py` | Gemini 3.5 Flash-Lite | `GOOGLE_API_KEY` in `.env` or Streamlit secrets |

```bash
pip install -r requirements.txt
streamlit run app_cloud.py   # or app.py
```

Set `RERANKER_MODEL=BAAI/bge-reranker-base` for faster CPU reranking (default: `BAAI/bge-reranker-large`).

## Evaluation
30 labelled ads (`evaluation/final_ads.json`) that were written before this configuration was run on them and not used to tune it.

| Metric | Result |
|---|---|
| Correct verdicts | 29/30 |
| Banned ads caught | 12/12 |
| Violating or restricted ads approved | 0 of 22 |
| Recall@5 / MRR | 100% / 0.86 |
| Faithfulness (Gemini as judge) | 95% |
| Verbatim policy quotes | 86% |
| Median latency (laptop CPU) | 4.9 s |
| Estimated cost per 1,000 reviews (list price) | $1.25 |

Limits: the set is small, hand-written, and covers policy categories similar to those used in development. Real ads are likely to be harder. The judge is the same model that writes the answers.

```bash
EVAL_SET=evaluation/final_ads.json EVAL_PAUSE_S=12 RERANKER_MODEL=BAAI/bge-reranker-base \
  python -m src.evaluation.evaluator
```
