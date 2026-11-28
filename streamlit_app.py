import os
from pathlib import Path
import streamlit as st

from src import config
from src.rag_pipeline import RAGPipeline
from src.llm import get_secret

# Page Configuration
st.set_page_config(
    page_title="Multi-Doc RAG Studio",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-title {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    .metric-badge {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-latency { background: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.4); }
    .badge-tokens  { background: rgba(139, 92, 246, 0.2); color: #c084fc; border: 1px solid rgba(139, 92, 246, 0.4); }
    .badge-eval    { background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }
    .badge-sec     { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }
    .api-warn { background:#1e1b4b; border:1px solid #6366f1; border-radius:8px; padding:12px 16px; margin-bottom:12px; }
</style>
""", unsafe_allow_html=True)


# ── Check API key availability ────────────────────────────────────────────────
groq_key_present = bool(get_secret("GROQ_API_KEY", ""))

# Show a prominent warning banner if no API key
if not groq_key_present:
    st.error(
        "⚠️ **GROQ_API_KEY not configured** — The AI model cannot generate answers. "
        "Documents are retrieved via FAISS but answers will be raw extracts only.\n\n"
        "**To fix:** Go to your Streamlit Cloud app → ⚙️ Settings → Secrets and add:\n"
        "```toml\n"
        'GROQ_API_KEY = "your-groq-api-key"\n'
        'GROQ_MODEL   = "qwen/qwen3.8-27b"\n'
        'LLM_PROVIDER = "groq"\n'
        "```\n"
        "Get a free key at **console.groq.com**"
    )


@st.cache_resource(show_spinner="⚙️ Initializing RAG pipeline...")
def get_pipeline(_version="v3"):
    """Initializes and caches the RAG Pipeline. Change _version to bust cache."""
    return RAGPipeline()


pipeline = get_pipeline()

# Session State for Chat History
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "👋 Hello! I am your **Enterprise RAG AI Assistant**.\n\n"
                "Upload documents in the sidebar (`.pdf`, `.docx`, `.txt`, `.csv`, `.json`), "
                "then ask me anything about them. I will search with **FAISS** cosine similarity "
                "and generate a grounded answer using **Groq AI** — with live telemetry for "
                "⏱️ Latency, 🪙 Token Efficiency, 🎯 Reliability, and 🛡️ Security!"
            )
        }
    ]

# ==========================================
# Sidebar: Document Management & Settings
# ==========================================
with st.sidebar:
    st.markdown("### 📁 Document Ingestion")
    uploaded_files = st.file_uploader(
        "Upload files (.pdf, .docx, .txt, .csv, .json)",
        type=["pdf", "docx", "txt", "md", "csv", "json"],
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("⚡ Ingest into FAISS", use_container_width=True, type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            total = len(uploaded_files)
            total_chunks = 0

            for idx, file in enumerate(uploaded_files):
                status_text.text(f"Processing ({idx+1}/{total}): {file.name}")
                save_path = config.UPLOAD_DIR / file.name
                with open(save_path, "wb") as f:
                    f.write(file.getbuffer())

                res = pipeline.ingest_file(save_path)
                total_chunks += res.get("chunks_added", 0)
                progress_bar.progress((idx + 1) / total)

            status_text.empty()
            progress_bar.empty()
            st.success(f"✅ Indexed {total} file(s) → +{total_chunks} FAISS chunks!")
            st.rerun()

    st.markdown("---")
    st.markdown("### 📊 FAISS Vector Store")
    stats = pipeline.get_stats()

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Vectors", stats.get("total_vectors", 0))
    with col2:
        st.metric("Dimensions", stats.get("dimension", 384))

    sources = stats.get("sources", [])
    if sources:
        st.markdown("**Indexed Documents:**")
        for s in sources:
            st.markdown(f"- 📄 `{s}`")
    else:
        st.caption("No documents in FAISS index yet. Upload and ingest files above.")

    if st.button("🗑️ Reset FAISS Index", use_container_width=True):
        pipeline.reset_index()
        st.session_state.messages = [
            {"role": "assistant", "content": "🗑️ FAISS vector store has been cleared. Upload new documents to begin."}
        ]
        st.rerun()

    st.markdown("---")
    st.markdown("### ⚙️ Generation Settings")

    # Only show Groq models (remove local Ollama from cloud app)
    model_choice = st.selectbox(
        "Model Backend",
        options=[
            "qwen/qwen3.8-27b",
            "allam-2-7b",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ],
        index=0,
        help="Choose the Groq AI model for answer generation."
    )

    top_k = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=8, value=4,
                      help="Number of document chunks retrieved from FAISS.")

    # Apply model dynamically via pipeline helper (safe for all pipeline versions)
    if hasattr(pipeline, "set_model"):
        pipeline.set_model(model_choice)
    elif hasattr(pipeline, "llm_client") and hasattr(pipeline.llm_client, "model"):
        pipeline.llm_client.model = model_choice

    st.markdown("---")
    # API key status indicator
    if groq_key_present:
        st.success("🟢 Groq API — Connected")
    else:
        st.error("🔴 Groq API — Not configured")
        st.caption("Add GROQ_API_KEY to Streamlit Secrets to enable full AI answers.")


# ==========================================
# Main Chat Area
# ==========================================
st.markdown('<div class="main-title">Multi-Doc RAG Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Semantic Search · Grounded Generation · Live Performance Telemetry</div>', unsafe_allow_html=True)


def render_telemetry_badges(lat, tok, ev, sec):
    """Renders the compact inline telemetry badges."""
    total_ms   = lat.get("total_latency_ms", 0)
    total_tok  = tok.get("total_tokens", 0)
    tps        = tok.get("tokens_per_second", 0)
    risk       = ev.get("risk_badge", "🟢 Low")
    threat     = sec.get("threat_level", "None")
    st.markdown(f"""
    <div style="margin: 8px 0;">
        <span class="metric-badge badge-latency">⏱️ {total_ms} ms</span>
        <span class="metric-badge badge-tokens">🪙 {total_tok} tokens ({tps} t/s)</span>
        <span class="metric-badge badge-eval">🎯 {risk} Hallucination Risk</span>
        <span class="metric-badge badge-sec">🛡️ Security: {threat}</span>
    </div>
    """, unsafe_allow_html=True)


def render_telemetry_expander(lat, tok, ev, sec, sources):
    """Renders the full expandable telemetry panel."""
    with st.expander("🔍 Deep Telemetry & Verification (Latency, Tokens, Eval, Security)"):
        tab_lat, tab_tok, tab_eval, tab_sec, tab_src = st.tabs([
            "⏱️ Latency", "🪙 Token Efficiency", "🎯 Evaluation", "🛡️ Security", "📚 Context Sources"
        ])

        with tab_lat:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Embedding Time",   f"{lat.get('embedding_ms', 0)} ms")
            c2.metric("FAISS Search",     f"{lat.get('faiss_search_ms', 0)} ms")
            c3.metric("LLM Generation",   f"{lat.get('llm_generation_ms', 0)} ms")
            c4.metric("Total Latency",    f"{lat.get('total_latency_ms', 0)} ms")

        with tab_tok:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Prompt Tokens",      tok.get("prompt_tokens", 0))
            c2.metric("Completion Tokens",  tok.get("completion_tokens", 0))
            c3.metric("Generation Speed",   f"{tok.get('tokens_per_second', 0)} t/s")
            c4.metric("Context Utilization",f"{tok.get('context_utilization_pct', 0)}%")

        with tab_eval:
            c1, c2, c3 = st.columns(3)
            c1.metric("Groundedness Score",
                      f"{ev.get('groundedness_score', 0)} / 5.0 ({ev.get('groundedness_pct', 0)}%)")
            c2.metric("Hallucination Risk", ev.get("risk_badge", "🟢 Low"))
            c3.metric("Avg Similarity",     f"{ev.get('avg_similarity_score', 0)}")
            st.caption(f"**Reliability Verdict:** {ev.get('verdict', 'N/A')}")

        with tab_sec:
            c1, c2 = st.columns(2)
            c1.metric("Prompt Injection", "Passed 🟢" if sec.get("is_safe", True) else "Blocked 🔴")
            c2.metric("Threat Level",     sec.get("threat_level", "None"))
            if sec.get("flags"):
                st.warning(f"Security Flags: {', '.join(sec.get('flags', []))}")
            else:
                st.info("✅ Input passed all sanitization and security guardrails.")

        with tab_src:
            if sources:
                for idx, src in enumerate(sources, 1):
                    loc   = f", Page {src['page']}" if src.get("page") else (f", Row {src['row']}" if src.get("row") else "")
                    score = src.get("score", "N/A")
                    st.markdown(f"**Chunk {idx}** — `{src['source']}{loc}` · Cosine Similarity: `{score}`")
                    st.caption(src.get("text_preview", ""))
            else:
                st.caption("No document sources retrieved for this query.")


# Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "telemetry" in msg:
            t       = msg["telemetry"]
            sources = msg.get("sources", [])
            render_telemetry_badges(t.get("latency", {}), t.get("tokens", {}),
                                    t.get("evaluation", {}), t.get("security", {}))
            render_telemetry_expander(t.get("latency", {}), t.get("tokens", {}),
                                      t.get("evaluation", {}), t.get("security", {}), sources)


# Handle User Input
if prompt := st.chat_input("Ask a question about your uploaded documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching FAISS index & generating grounded answer..."):
            result      = pipeline.query(prompt, top_k=top_k)
            answer_text = result.get("answer", "No response generated.")
            sources     = result.get("sources", [])
            lat         = result.get("latency", {})
            tok         = result.get("tokens", {})
            ev          = result.get("evaluation", {})
            sec         = result.get("security", {})

        st.markdown(answer_text)
        render_telemetry_badges(lat, tok, ev, sec)
        render_telemetry_expander(lat, tok, ev, sec, sources)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer_text,
            "sources": sources,
            "telemetry": {
                "latency":    lat,
                "tokens":     tok,
                "evaluation": ev,
                "security":   sec
            }
        })
