# Google Ads Policy RAG — v2

Reviews ad copy against Google Ads policies and returns a verdict (allowed, restricted, disallowed or unclear) with the policy sections behind it.

## Features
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
Gemini 3.5 Flash-Lite with `bge-reranker-base`, on a small hand-written test set.

| Metric | Result |
|---|---|
| Decision accuracy (10 ads) | 10/10 |
| Policy section match (9 ads) | 77.8% |
| Recall@5 (9 ads) | 77.8% |
| MRR | 0.722 |
| Precision@5 | 51.1% |
| Median latency (local CPU) | 4.5 s |

The test ads were also used while developing the pipeline, so accuracy on unseen ads is likely to be lower.

```bash
EVAL_PAUSE_S=12 LLM_PROVIDER=gemini RERANKER_MODEL=BAAI/bge-reranker-base \
  python -m src.evaluation.evaluator --skip-ragas
```
