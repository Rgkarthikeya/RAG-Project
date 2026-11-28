import os
from pathlib import Path
import streamlit as st

from src import config
from src.rag_pipeline import RAGPipeline

# Page Configuration
st.set_page_config(
    page_title="FAISS + Llama RAG Studio",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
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
    .metric-box {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
    }
    .source-card {
        background-color: #1e293b;
        border-left: 4px solid #3b82f6;
        padding: 10px 14px;
        margin-bottom: 10px;
        border-radius: 4px;
        font-size: 0.88rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_pipeline():
    """Initializes and caches the RAG Pipeline."""
    return RAGPipeline()


pipeline = get_pipeline()

# Session State for Chat History
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "👋 Hello! I am your **RAG AI Assistant**. Upload your documents in the sidebar (`.pdf`, `.docx`, `.txt`, `.csv`, `.json`), and I will chunk, vectorize with **FAISS**, and answer your questions with source citations!"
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
            st.success(f"Successfully indexed {total} file(s) into FAISS (+{total_chunks} chunks)!")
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
        st.caption("No documents in FAISS index yet.")

    if st.button("🗑️ Reset FAISS Index", use_container_width=True):
        pipeline.reset_index()
        st.session_state.messages = [
            {"role": "assistant", "content": "FAISS vector store has been cleared."}
        ]
        st.rerun()

    st.markdown("---")
    st.markdown("### ⚙️ Generation Settings")
    model_choice = st.selectbox(
        "Model Backend",
        options=[
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "allam-2-7b",
            "llama3.2 (Local Ollama)"
        ],
        index=0
    )

    top_k = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=8, value=4)

    # Apply model switch if changed
    if "ollama" in model_choice.lower():
        pipeline.llm_client = pipeline.llm_client = pipeline.llm_client
    else:
        pipeline.llm_client.model = model_choice


# ==========================================
# Main Chat Area
# ==========================================
st.markdown('<div class="main-title">Multi-Doc RAG Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Powered by FAISS Vector Storage, Semantic Chunking & Llama/Groq Inference</div>', unsafe_allow_html=True)

# Render Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander(f"📚 Retrieved Context ({len(msg['sources'])} chunks)"):
                for idx, src in enumerate(msg["sources"], 1):
                    loc = f", Page {src['page']}" if src.get("page") else (f", Row {src['row']}" if src.get("row") else "")
                    score = src.get("score", "N/A")
                    st.markdown(f"**Chunk {idx}** — `{src['source']}{loc}` (Similarity Score: `{score}`)")
                    st.caption(src["text_preview"])

# Handle User Input
if prompt := st.chat_input("Ask a question about your uploaded documents..."):
    # Append user prompt
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Assistant Response
    with st.chat_message("assistant"):
        with st.spinner("Searching FAISS index & generating answer..."):
            result = pipeline.query(prompt, top_k=top_k)
            answer_text = result.get("answer", "No response generated.")
            sources = result.get("sources", [])

            st.markdown(answer_text)

            if sources:
                with st.expander(f"📚 Retrieved Context ({len(sources)} chunks)"):
                    for idx, src in enumerate(sources, 1):
                        loc = f", Page {src['page']}" if src.get("page") else (f", Row {src['row']}" if src.get("row") else "")
                        score = src.get("score", "N/A")
                        st.markdown(f"**Chunk {idx}** — `{src['source']}{loc}` (Similarity Score: `{score}`)")
                        st.caption(src["text_preview"])

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer_text,
                "sources": sources
            })
