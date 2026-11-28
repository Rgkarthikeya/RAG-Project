# Multi-Document RAG Pipeline (FAISS + Llama)

An enterprise-ready **Retrieval-Augmented Generation (RAG)** pipeline designed to ingest multiple document types, perform semantic chunking, store vector representations in **FAISS**, retrieve context via **cosine similarity search**, and generate grounded answers through **Llama models** (via Groq Cloud API or Ollama local inference).

---

## 🌟 Key Features

1. **Multi-Format Document Ingestion**:
   - 📄 **PDF** (`.pdf`) - Page-by-page extraction with page metadata.
   - 📝 **Word Documents** (`.docx`) - Paragraphs and structured table extraction.
   - 📋 **Plain Text & Markdown** (`.txt`, `.md`) - Raw text with encoding fallback.
   - 📊 **CSV Data** (`.csv`) - Tabular row-by-row key-value contextualization.
   - 🗄️ **JSON Data** (`.json`) - Structured data indexing.

2. **Recursive Text Chunking**:
   - Context-preserving recursive character splitter with configurable `chunk_size` and `chunk_overlap`.
   - Tracks document source, page number, row number, and chunk index for provenance.

3. **FAISS Vector Store & Similarity Search**:
   - `faiss.IndexFlatIP` indexing for normalized cosine similarity search.
   - Persistent index storage on disk (`faiss_index/index.faiss` and `faiss_index/metadata.json`).
   - Incremental vector indexing (add new documents without rebuilding from scratch).

4. **Llama Model Integration**:
   - **Groq Cloud API** (Default): Ultra-fast inference with `llama-3.3-70b-versatile` or `llama-3.1-8b-instant`.
   - **Ollama** (Local): Offline private inference with `llama3.2` or `llama3.1`.
   - **Context Citation Prompt**: Enforces strict grounding—quotes document sources and page/row coordinates.

5. **Dual User Interfaces**:
   - **Web UI** (`app.py`): Clean, responsive web dashboard with drag-and-drop document upload, real-time FAISS statistics, and chat interface.
   - **CLI Tool** (`cli.py`): Command-line batch ingestion, interactive chat mode, and similarity search debugging.

---

## 📁 Project Structure

```
RAG project/
├── app.py                     # Modern Web UI (Flask + HTML5/CSS3)
├── cli.py                     # Command-line interface (ingest, query, chat, stats, reset)
├── requirements.txt           # Project dependencies
├── .env.example               # Environment variables template
├── .env                       # Active configuration file
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration loader & defaults
│   ├── loaders.py             # Multi-format document loaders (PDF, DOCX, TXT, CSV, JSON)
│   ├── chunker.py             # Recursive character text chunker
│   ├── embeddings.py          # Embedding backends (SentenceTransformers + lightweight fallback)
│   ├── vector_store.py        # FAISS index manager & similarity search
│   ├── llm.py                 # Llama model integration (Groq, Ollama, & synthesizer)
│   └── rag_pipeline.py        # End-to-end RAG orchestrator
├── data/
│   ├── uploads/               # Uploaded documents
│   └── sample_docs/           # Ready-to-use sample documents (PDF, DOCX, TXT, CSV, JSON)
└── faiss_index/               # Saved FAISS index and chunk metadata
```

---

## 🚀 Quick Start

### 1. Configure Environment Variables
Copy `.env.example` to `.env` and configure your preferred Llama provider:

```bash
# For high-speed Cloud Llama (Get free key from https://console.groq.com/keys):
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile

# OR for Local Offline Llama (via Ollama):
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

### 2. Ingest Documents into FAISS

To ingest sample documents:
```bash
python cli.py ingest data/sample_docs
```

To ingest any custom file or folder:
```bash
python cli.py ingest "C:/path/to/my_file.pdf"
python cli.py ingest "C:/path/to/my_documents_folder"
```

### 3. Query the Pipeline via CLI

Ask questions directly from your terminal:
```bash
python cli.py query "Which host is the PostgreSQL Primary and how much RAM does it have?"
```

Or start an interactive terminal chat session:
```bash
python cli.py chat
```

### 4. Launch the Interactive Web Studio

Start the web interface:
```bash
python app.py
```
Open your browser at: **`http://127.0.0.1:5000`**

- Upload any `.pdf`, `.docx`, `.txt`, `.csv`, or `.json` file.
- View real-time vector counts and indexed documents.
- Ask questions and view answers with similarity scores and source citations!

---

## 🛠️ CLI Reference

| Command | Description | Example |
|---|---|---|
| `python cli.py ingest <path>` | Ingests a single file or an entire directory into FAISS | `python cli.py ingest data/sample_docs` |
| `python cli.py query "<prompt>"` | Executes similarity search and prompts Llama | `python cli.py query "What is the RTO SLA?"` |
| `python cli.py chat` | Starts an interactive chat loop | `python cli.py chat` |
| `python cli.py stats` | Displays FAISS vector count and indexed sources | `python cli.py stats` |
| `python cli.py reset` | Clears all vectors and indexed metadata | `python cli.py reset` |
