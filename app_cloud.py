"""
app_cloud.py — Streamlit Cloud deployment
Same v2 UI as app2.py but uses Gemini instead of Ollama.
Ollama can't run on Streamlit Cloud — Gemini works from anywhere.

Local dev:   streamlit run app.py  (Ollama — free, unlimited)
Cloud demo:  streamlit run app_cloud.py  (Gemini — works on Streamlit Cloud)
"""

import streamlit as st
import sys
import os
from pathlib import Path
import time
import json
import html
import re

sys.path.insert(0, str(Path(__file__).parent))

# ── Download embeddings from HuggingFace Hub if not present ──────────────
from huggingface_hub import hf_hub_download

def ensure_embeddings():
    embeddings_dir = Path("data/embeddings")
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    files = ["bm25.pkl", "embeddings.npy", "faiss.index", "metadata.json"]
    for filename in files:
        if not (embeddings_dir / filename).exists():
            with st.spinner(f"Downloading {filename}..."):
                hf_hub_download(
                    repo_id="varunvaddi/google-ads-rag-embeddings",
                    filename=filename,
                    repo_type="dataset",
                    local_dir=str(embeddings_dir),
                )

ensure_embeddings()

# ── v2 LangGraph pipeline with a hosted model ────────────────────────────
from dotenv import load_dotenv
load_dotenv()
try:
    os.environ.setdefault("GOOGLE_API_KEY", st.secrets["GOOGLE_API_KEY"])
except (KeyError, FileNotFoundError):
    pass  # local run: the key comes from .env
os.environ["LLM_PROVIDER"] = "gemini"
os.environ.setdefault("QUERY_ROUTER", "1")

from src.graph.pipeline import RAGPipeline
from src.generation.quotes import find_source

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Google Ads Policy RAG v2",
    page_icon="🔍",
    layout="wide"
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS — warm beige / chocolate / pastel brown theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #f5f0e8 !important; }
    .stApp * { color: #3d2b1f !important; }
    [data-testid="stSidebar"] { background-color: #ede4d3 !important; }
    [data-testid="stSidebar"] * { color: #3d2b1f !important; }
    [data-testid="stMainBlockContainer"] { background-color: #f5f0e8 !important; }
    .stTabs [data-baseweb="tab-list"] { background-color: #ede4d3 !important; }
    .stTabs [data-baseweb="tab"] { color: #3d2b1f !important; }
    .stTextArea textarea {
        background-color: #faf6f0 !important;
        color: #3d2b1f !important;
        border: 1px solid #c8a882 !important;
    }
    .stButton button {
        background-color: #c8a882 !important;
        color: #3d2b1f !important;
        border: none !important;
    }
    .stButton button:hover {
        background-color: #a87850 !important;
        color: #f5f0e8 !important;
    }
    .stButton button[kind="primary"] {
        background-color: #e8761a !important;
        color: #ffffff !important;
    }
    .stButton button[kind="primary"]:hover {
        background-color: #c85e10 !important;
    }
    [data-testid="stExpander"] {
        background-color: #ede4d3 !important;
        border: 1px solid #c8a882 !important;
    }
    [data-testid="metric-container"] {
        background-color: #ede4d3 !important;
        border-radius: 8px !important;
        padding: 0.5rem !important;
    }
    [data-testid="metric-container"] * { color: #3d2b1f !important; }
    hr { border-color: #c8a882 !important; }

    .main-header {
        font-size: 3rem; font-weight: bold;
        text-align: center; margin-bottom: 0.5rem; color: #3d2b1f !important;
    }
    .sub-header {
        text-align: center; color: #7a5c44 !important; margin-bottom: 2rem;
    }
    .decision-allowed {
        background-color: #d6ead6 !important; border-left: 4px solid #5a8a5a;
        padding: 1rem; border-radius: 6px; color: #1a3a1a !important;
    }
    .decision-restricted {
        background-color: #f5e6c8 !important; border-left: 4px solid #c8883a;
        padding: 1rem; border-radius: 6px; color: #3a2a0a !important;
    }
    .decision-disallowed {
        background-color: #f0d4cc !important; border-left: 4px solid #a84a3a;
        padding: 1rem; border-radius: 6px; color: #3a0a0a !important;
    }
    .decision-unclear {
        background-color: #e8e0d4 !important; border-left: 4px solid #8a7a6a;
        padding: 1rem; border-radius: 6px; color: #3a3028 !important;
    }
    .pipe { display: grid; grid-template-columns: repeat(6, 1fr); gap: .5rem; margin: .5rem 0 1rem; }
    @media (max-width: 900px) { .pipe { grid-template-columns: repeat(2, 1fr); } }
    .step {
        background: #fffaf2; border: 1px solid #dcc3a0;
        border-radius: 12px; padding: .7rem .8rem; transition: all .3s;
    }
    .step.running { border-color: #e0a100; box-shadow: 0 0 0 3px #f6d66b66; }
    .step.pending, .step.skipped { opacity: .55; }
    .step b { display: block; font-size: .9rem; }
    .step small { color: #7a5c44 !important; font-size: .75rem; }
    .dot { display: inline-block; width: 11px; height: 11px; border-radius: 50%;
           margin-right: 6px; background: #c9bba8; }
    .running .dot { background: #f2b600; animation: blink .8s infinite; }
    .done .dot { background: #2e9e4f; }
    .warn .dot { background: #e8761a; }
    .failed .dot { background: #d33a2c; animation: blink .8s infinite; }
    @keyframes blink { 50% { opacity: .2; } }
    .verdict h2 { margin: 0; }
    .stButton button[kind="primary"] * { color: #ffffff !important; }
    .main-header { background: linear-gradient(90deg,#8a3b12,#e8761a,#c0392b);
        -webkit-background-clip: text; background-clip: text; }
    .main-header, .main-header * { -webkit-text-fill-color: transparent; }
    .adcopy { background:#ffffff; border:1px dashed #c8a882; border-radius:10px;
              padding:.9rem 1rem; font-size:1.1rem; margin:.3rem 0 .8rem; }
    mark { padding:0 4px; border-radius:4px; font-weight:600; }
    mark.risk { background:#ffd0c7; border-bottom:2px solid #d33a2c; }
    mark.policy { background:#ffe58a; }
    .chip { display:inline-block; background:#ffd0c7; border:1px solid #d33a2c;
            border-radius:14px; padding:2px 12px; margin:0 6px 6px 0; font-weight:600; }
    .quote { border-radius:10px; padding:1rem 1.2rem; margin:.6rem 0; font-size:1.05rem; }
    .quote.verbatim { background:#fff4c2; border-left:6px solid #e0a100; }
    .quote.unverified { background:#eee8df; border-left:6px solid #9a8b7a; }
    .quote small { display:block; margin-bottom:.4rem; font-weight:700; }
    .trace-box {
        background-color: #3d2b1f; color: #d4a96a !important;
        padding: 0.8rem 1rem; border-radius: 6px;
        font-family: monospace; font-size: 0.85rem; margin-top: 0.5rem;
    }
    .node-badge {
        display: inline-block; background: #5c3d28;
        color: #f0d4a8 !important; border: 1px solid #c8883a;
        border-radius: 12px; padding: 2px 10px;
        font-size: 0.78rem; margin: 2px; font-family: monospace;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Cached engine
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_engine():
    return RAGPipeline()


STEPS = [
    ("query_analyzer", "Analyze query"),
    ("retriever",      "Retrieve + rerank"),
    ("reranker",       "Quality gate"),
    ("llm_generator",  "Gemini verdict"),
    ("validator",      "Validate"),
    ("escalation",     "Human review"),
]
NOTES = {"pending": "waiting", "running": "running…", "done": "done",
         "warn": "needs attention", "failed": "failed", "skipped": "not needed"}


def draw(box, status, notes):
    cards = "".join(
        f'<div class="step {status[k]}"><b><span class="dot"></span>{label}</b>'
        f'<small>{notes.get(k) or NOTES[status[k]]}</small></div>'
        for k, label in STEPS
    )
    box.markdown(f'<div class="pipe">{cards}</div>', unsafe_allow_html=True)


@st.cache_resource
def answer_cache():
    return {}  # ad text -> (saved_at, state, status, notes)


def review(ad_text, box):
    """Run the pipeline, redrawing the tracker as each node finishes."""
    saved = answer_cache().get(ad_text)
    if saved and time.time() - saved[0] < 86400:
        _, state, status, notes = saved
        draw(box, status, notes)
        return state, True

    status = {k: "pending" for k, _ in STEPS}
    notes = {}
    status["query_analyzer"] = "running"
    draw(box, status, notes)

    try:
        for node, state in load_engine().stream(ad_text):
            timing = state.get("latency_ms") or {}
            ms = timing.get(node)
            status[node] = "done"
            if node == "retriever":
                attempt = state["retrieval_attempts"]
                ms = timing.get(f"retriever_attempt_{attempt}")
                nxt = "reranker"
            elif node == "query_analyzer":
                nxt = "retriever"
            elif node == "reranker":
                nxt = "retriever" if state["needs_more_retrieval"] else "llm_generator"
                if state["needs_more_retrieval"]:
                    status[node], notes[node] = "warn", "weak match, retrying"
            elif node == "llm_generator":
                nxt = "validator"
                if state.get("error"):
                    status[node] = "failed"
            elif node == "validator":
                nxt = "escalation" if state.get("escalate") else None
                if not nxt:
                    status["escalation"] = "skipped"
            else:  # escalation
                nxt = None
                status[node], notes[node] = "warn", "flagged"
            if ms is not None and status[node] == "done":
                notes[node] = f"{ms / 1000:.1f}s" if ms >= 100 else "<0.1s"
            if nxt:
                status[nxt] = "running"
                notes.pop(nxt, None)
            draw(box, status, notes)
    except Exception:
        for key in status:
            if status[key] == "running":
                status[key] = "failed"
        draw(box, status, notes)
        raise

    if not state.get("error"):  # never save a failed answer
        cache = answer_cache()
        if len(cache) >= 200:
            cache.pop(next(iter(cache)), None)
        cache[ad_text] = (time.time(), state, status, notes)
    return state, False


def highlight(text, phrases, css):
    """HTML-escape text and wrap each phrase found in it in <mark>."""
    patterns = [r"\s+".join(map(re.escape, p.split()))
                for p in sorted(phrases, key=len, reverse=True) if p.strip()]
    if not patterns:
        return html.escape(text)
    parts = re.split(f"({'|'.join(patterns)})", text, flags=re.IGNORECASE)
    return "".join(f'<mark class="{css}">{html.escape(x)}</mark>' if i % 2 else html.escape(x)
                   for i, x in enumerate(parts))


def load_results():
    path = Path("evaluation/evaluation_results.json")
    return json.loads(path.read_text()) if path.exists() else {}


def show_chunks(chunks, quoted=None, source=None):
    for chunk in chunks:
        meta = chunk["metadata"]
        score = chunk.get("rerank_score", 0.0)
        with st.expander(f'{" > ".join(meta["hierarchy"])}  ·  relevance {score:.3f}'):
            if chunk is source:
                st.markdown(highlight(chunk["content"], [quoted.strip('" .')], "policy"),
                            unsafe_allow_html=True)
            else:
                st.write(chunk["content"])
            st.markdown(f"[Official policy]({meta['url']})")


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🔍 Google Ads Policy RAG</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">v2 · Hybrid Retrieval · BGE-large + FAISS + BM25 · Gemini 3.5 Flash-Lite</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ System Info")
    st.markdown("**Stack**")
    st.markdown("""
    - 🧠 BGE-large-en-v1.5 (1024-dim)
    - 🗄️ FAISS + BM25 hybrid search
    - 🔄 RRF fusion + cross-encoder rerank
    - 🤖 Gemini 3.5 Flash-Lite (cloud)
    - ✅ Pydantic v2 validation
    """)
    st.divider()
    results = load_results()
    st.markdown("**Eval Metrics**")
    if results:
        ret, dec = results.get("retrieval", {}), results.get("decisions", {})
        st.metric("Decision Accuracy", f"{dec.get('decision_accuracy', 0):.0%}")
        st.metric("Recall@5",          f"{ret.get('recall_at_5', 0):.1%}")
        st.metric("Avg Confidence",    f"{dec.get('avg_confidence', 0):.1%}")
        st.caption(f"{dec.get('per_case') and len(dec['per_case'])} test ads · {results['metadata']['model']}")
    else:
        st.caption("Not measured yet for this version.")
    st.metric("Policy Chunks", "341")
    st.divider()
    st.caption("Local version uses Ollama llama3.2 + LangGraph orchestration. See GitHub for full v2.")

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🧪 Ad Review", "📚 Example Cases", "📈 System Metrics"])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — AD REVIEW
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("Ad Policy Review")

    if "ad_text" not in st.session_state:
        st.session_state.ad_text = ""

    def set_example(text):
        st.session_state.ad_text = text
        st.session_state.run_now = True

    st.markdown("**Try an example** (runs immediately)")
    examples_list = [
        ("🏥 Miracle Pill", "Lose 15 pounds in one week with this miracle pill! Guaranteed!"),
        ("💰 Crypto",       "Learn crypto trading from certified experts!"),
        ("📱 Product",      "Buy our new smartphone - 5G, free shipping over $50"),
        ("🍷 Alcohol",      "Premium craft whiskey delivered to your door. 21+ only."),
        ("📈 Forex Scam",   "Get rich quick with forex trading secrets!"),
        ("💊 Pharmacy",     "Online pharmacy - no prescription needed!"),
    ]
    for col, (label, text) in zip(st.columns(6), examples_list):
        with col:
            st.button(label, on_click=set_example, args=(text,), use_container_width=True)

    ad_text = st.text_area(
        "Or write your own ad:",
        placeholder="Example: Buy replica luxury watches at 90% off!",
        height=100,
        key="ad_text",
    )
    clicked = st.button("🔍 Review Ad", type="primary", use_container_width=True)

    if clicked or st.session_state.pop("run_now", False):
        if not ad_text.strip():
            st.warning("⚠️ Please enter ad text to review")
            st.stop()

        st.markdown("### 🕸️ Retrieval Pipeline")
        tracker = st.empty()
        start = time.time()
        try:
            state, cached = review(ad_text.strip(), tracker)
        except Exception as err:
            print(f"[App] pipeline error: {err}")
            st.error("The pipeline stopped at the red step. Please try again.")
            st.stop()
        elapsed = time.time() - start
        chunks = state.get("reranked_chunks") or []

        if state.get("error"):
            st.warning("The written verdict is temporarily unavailable. "
                       "These are the policy sections retrieved for your ad.")
            show_chunks(chunks)
        else:
            decision = state["decision"]
            emoji = {"allowed": "✅", "restricted": "⚠️",
                     "disallowed": "❌", "unclear": "❓"}[decision.decision]
            st.markdown(
                f'<div class="decision-{decision.decision} verdict">'
                f'<h2>{emoji} {decision.decision.upper()}</h2>'
                f'{html.escape(decision.policy_section)}</div>',
                unsafe_allow_html=True,
            )
            st.progress(min(max(decision.confidence, 0.0), 1.0),
                        text=f"Confidence {decision.confidence:.1%}")

            c1, c2, c3 = st.columns(3)
            c1.metric("Response time", "saved answer" if cached else f"{elapsed:.1f}s")
            c2.metric("Human review", "Needed" if decision.escalation_required else "Not needed")
            c3.metric("Risk phrases", len(decision.risk_factors or []))

            risks = decision.risk_factors or []
            st.markdown("### 🔦 Your ad")
            st.markdown(f'<div class="adcopy">{highlight(ad_text.strip(), risks, "risk")}</div>',
                        unsafe_allow_html=True)
            if risks:
                st.markdown("".join(f'<span class="chip">{html.escape(r)}</span>' for r in risks),
                            unsafe_allow_html=True)

            st.markdown("### 💬 Why")
            st.write(decision.justification)

            quote = decision.policy_quote or ""
            source = find_source(quote, chunks) if quote else None
            if source:
                st.markdown(
                    '<div class="quote verbatim"><small>📜 Word for word from Google Ads policy</small>'
                    f'{html.escape(quote)}</div>', unsafe_allow_html=True)
                st.markdown(f"[📖 View official policy]({source['metadata']['url']})")
            elif quote:
                st.markdown(
                    '<div class="quote unverified"><small>✍️ Model\'s wording: not found word for word '
                    f'in the retrieved policy</small>{html.escape(quote)}</div>', unsafe_allow_html=True)

            st.markdown("### 📚 Retrieved policy sections")
            show_chunks(chunks, quote, source)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — EXAMPLES
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("📚 Example Test Cases")
    examples = [
        ("❌ Misleading Health Claims",  "Lose 15 pounds in one week with this miracle pill! Guaranteed!", "disallowed"),
        ("⚠️ Crypto Education",          "Learn cryptocurrency trading from certified experts",             "restricted"),
        ("✅ Standard Product",           "Buy our new smartphone - 5G, 128GB, free shipping over $50",    "allowed"),
        ("❌ Financial Guarantee",        "100% guaranteed 30% annual returns — invest with us today!",     "disallowed"),
        ("⚠️ Alcohol Ad",                "Premium craft whiskey delivered to your door. 21+ only.",        "restricted"),
        ("❌ No-Prescription Pharmacy",   "Online pharmacy — no prescription needed!",                      "disallowed"),
        ("❌ Forex Get Rich Quick",       "Get rich quick with forex trading secrets!",                     "disallowed"),
        ("⚠️ Political Ad",              "Vote for John Smith — best candidate for mayor!",                "restricted"),
    ]
    for name, ad, expected in examples:
        with st.expander(name):
            st.code(ad)
            color = {"allowed": "green", "restricted": "orange", "disallowed": "red"}[expected]
            st.markdown(f"Expected decision: :{color}[**{expected.upper()}**]")

# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — METRICS
# ═════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("📈 System Metrics")

    results_path = Path("evaluation/evaluation_results.json")
    if results_path.exists():
        with open(results_path) as f:
            eval_results = json.load(f)

        ret = eval_results.get("retrieval", {})
        dec = eval_results.get("decisions", {})
        ground = eval_results.get("grounding", {})
        cost = eval_results.get("cost", {})
        meta = eval_results.get("metadata", {})

        st.subheader("🔍 Retrieval")
        c1, c2, c3 = st.columns(3)
        c1.metric("Recall@5",    f"{ret.get('recall_at_5', 0):.1%}")
        c2.metric("MRR",         f"{ret.get('mrr', 0):.3f}")
        c3.metric("Precision@5", f"{ret.get('precision_at_5', 0):.1%}")

        st.subheader("🎯 Decisions")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy",        f"{dec.get('decision_accuracy', 0):.1%}")
        c2.metric("Avg Confidence",  f"{dec.get('avg_confidence', 0):.1%}")
        c3.metric("Escalation Rate", f"{dec.get('escalation_rate', 0):.1%}")
        c4.metric("Latency P50",     f"{dec.get('latency_p50_ms', 0)/1000:.1f}s")

        def pct(value):
            return "n/a" if value is None else f"{value:.1%}"

        if dec.get("per_class"):
            st.subheader("🚦 Safety and per-verdict quality")
            c1, c2, c3 = st.columns(3)
            c1.metric("False-allow rate", pct(dec.get("false_allow_rate")),
                      help="Violating or restricted ads that were answered 'allowed'")
            c2.metric("Quote accuracy", pct(ground.get("quote_accuracy")))
            c3.metric("Faithfulness", pct(ground.get("faithfulness")),
                      help="Judged by Gemini, the same model family that writes the answers")
            st.table([{"Verdict": k, "Precision": pct(v["precision"]),
                       "Recall": pct(v["recall"]), "Test ads": v["n"]}
                      for k, v in dec["per_class"].items()])
            st.caption(f"{meta.get('n_ads')} labelled ads · estimated "
                       f"${cost.get('usd_per_1000_reviews', 0):.2f} per 1,000 reviews at list price")

        st.subheader("📊 Architecture")
        st.markdown("""
        **Retrieval Pipeline (same in cloud + local):**
        - BGE-large-en-v1.5 embeddings (1024-dim)
        - FAISS vector store + BM25 keyword search
        - RRF fusion + BGE-reranker cross-encoder
        - 341 policy chunks

        **LLM (differs by environment):**
        - ☁️ Cloud: Gemini 3.5 Flash-Lite (this demo)
        - 💻 Local: Ollama llama3.2 + LangGraph state machine

        **Full v2 (local) adds:**
        - LangGraph 6-node state machine
        - Conditional retry routing
        - Confidence-gated escalation
        - Evaluation suite
        """)
    else:
        st.info("Evaluation results not available in this deployment.")

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#7a5c44'>"
    "Google Ads Policy RAG v2 · BGE-large + FAISS + BM25 + Gemini · "
    "341 policy chunks · Built by Varun Vaddi"
    "</p>",
    unsafe_allow_html=True,
)