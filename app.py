import os
import shutil
from pathlib import Path
from flask import Flask, render_template_string, request, jsonify

from src import config
from src.rag_pipeline import RAGPipeline

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(config.UPLOAD_DIR)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB max

pipeline = RAGPipeline()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FAISS + Llama RAG Studio</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg: #0f172a;
            --surface: #1e293b;
            --surface-hover: #334155;
            --primary: #3b82f6;
            --primary-hover: #2563eb;
            --accent: #10b981;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --border: #334155;
            --card-bg: #1e293b;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg);
            color: var(--text-main);
            display: flex;
            height: 100vh;
            overflow: hidden;
        }
        /* Sidebar */
        aside {
            width: 340px;
            background: var(--surface);
            border-right: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            padding: 24px;
            gap: 20px;
        }
        .logo-area {
            display: flex;
            align-items: center;
            gap: 12px;
            padding-bottom: 16px;
            border-bottom: 1px solid var(--border);
        }
        .logo-icon {
            background: linear-gradient(135deg, var(--primary), #8b5cf6);
            width: 38px;
            height: 38px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 1.1rem;
        }
        .logo-text h2 { font-size: 1.1rem; font-weight: 700; }
        .logo-text span { font-size: 0.75rem; color: var(--accent); }
        .section-title {
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            margin-bottom: 8px;
        }
        .stat-card {
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 12px 14px;
            margin-bottom: 8px;
        }
        .stat-row { display: flex; justify-content: space-between; font-size: 0.85rem; margin-bottom: 4px; }
        .stat-val { font-weight: 600; color: var(--text-main); }
        .upload-zone {
            border: 2px dashed var(--border);
            border-radius: 10px;
            padding: 24px 16px;
            text-align: center;
            cursor: pointer;
            transition: all 0.2s;
            background: rgba(15, 23, 42, 0.3);
        }
        .upload-zone:hover {
            border-color: var(--primary);
            background: rgba(59, 130, 246, 0.05);
        }
        .upload-zone input { display: none; }
        .btn {
            background: var(--primary);
            color: white;
            border: none;
            border-radius: 8px;
            padding: 10px 16px;
            font-weight: 500;
            font-size: 0.9rem;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            transition: background 0.2s;
            width: 100%;
        }
        .btn:hover { background: var(--primary-hover); }
        .btn-outline {
            background: transparent;
            border: 1px solid var(--border);
            color: var(--text-muted);
        }
        .btn-outline:hover { background: var(--surface-hover); color: var(--text-main); }
        .doc-list {
            flex: 1;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 6px;
        }
        .doc-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 8px 10px;
            border-radius: 6px;
            background: rgba(15, 23, 42, 0.4);
            font-size: 0.85rem;
        }
        .doc-badge {
            font-size: 0.7rem;
            padding: 2px 6px;
            border-radius: 4px;
            background: rgba(59, 130, 246, 0.2);
            color: var(--primary);
        }

        /* Main Chat Area */
        main {
            flex: 1;
            display: flex;
            flex-direction: column;
            height: 100vh;
            background: var(--bg);
        }
        header {
            padding: 18px 28px;
            border-bottom: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: var(--surface);
        }
        header h1 { font-size: 1.1rem; font-weight: 600; }
        .badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 0.8rem;
            background: rgba(16, 185, 129, 0.15);
            color: var(--accent);
            border: 1px solid rgba(16, 185, 129, 0.3);
        }
        .chat-container {
            flex: 1;
            overflow-y: auto;
            padding: 28px;
            display: flex;
            flex-direction: column;
            gap: 20px;
        }
        .message {
            display: flex;
            gap: 14px;
            max-width: 85%;
        }
        .message.user {
            align-self: flex-end;
            flex-direction: row-reverse;
        }
        .avatar {
            width: 36px;
            height: 36px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.9rem;
            font-weight: bold;
            flex-shrink: 0;
        }
        .avatar.assistant { background: linear-gradient(135deg, #3b82f6, #8b5cf6); }
        .avatar.user { background: #475569; }
        .bubble {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 16px 20px;
            line-height: 1.6;
            font-size: 0.95rem;
        }
        .message.user .bubble {
            background: var(--primary);
            border-color: var(--primary);
            color: white;
        }
        .citations {
            margin-top: 14px;
            padding-top: 12px;
            border-top: 1px solid rgba(255, 255, 255, 0.1);
            font-size: 0.8rem;
        }
        .citation-tag {
            display: inline-block;
            background: rgba(59, 130, 246, 0.15);
            color: #93c5fd;
            border: 1px solid rgba(59, 130, 246, 0.3);
            border-radius: 6px;
            padding: 4px 8px;
            margin: 4px 4px 4px 0;
        }
        .input-bar-container {
            padding: 20px 28px;
            border-top: 1px solid var(--border);
            background: var(--surface);
        }
        .input-bar {
            display: flex;
            gap: 12px;
            background: var(--bg);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 6px 10px;
        }
        .input-bar input {
            flex: 1;
            background: transparent;
            border: none;
            color: var(--text-main);
            font-size: 0.95rem;
            padding: 8px 10px;
            outline: none;
        }
        .input-bar button {
            background: var(--primary);
            color: white;
            border: none;
            border-radius: 6px;
            padding: 8px 16px;
            font-weight: 500;
            cursor: pointer;
        }
        .input-bar button:hover { background: var(--primary-hover); }
    </style>
</head>
<body>
    <aside>
        <div class="logo-area">
            <div class="logo-icon">L</div>
            <div class="logo-text">
                <h2>RAG Studio</h2>
                <span>FAISS + Llama Model</span>
            </div>
        </div>

        <div>
            <div class="section-title">Upload Documents</div>
            <div class="upload-zone" onclick="document.getElementById('file-input').click()">
                <svg width="28" height="28" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24" style="margin: 0 auto 8px; color: var(--primary);">
                    <path stroke-linecap="round" stroke-linejoin="round" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"/>
                </svg>
                <div style="font-size: 0.85rem; font-weight: 500;">Click to upload</div>
                <div style="font-size: 0.75rem; color: var(--text-muted); margin-top: 4px;">PDF, DOCX, TXT, MD, CSV, JSON</div>
                <input type="file" id="file-input" multiple onchange="uploadFiles(this.files)">
            </div>
        </div>

        <div>
            <div class="section-title">FAISS Vector Store</div>
            <div class="stat-card">
                <div class="stat-row">
                    <span style="color: var(--text-muted);">Indexed Vectors</span>
                    <span class="stat-val" id="stat-vectors">0</span>
                </div>
                <div class="stat-row">
                    <span style="color: var(--text-muted);">Embedding Dim</span>
                    <span class="stat-val" id="stat-dim">-</span>
                </div>
                <div class="stat-row">
                    <span style="color: var(--text-muted);">Total Chunks</span>
                    <span class="stat-val" id="stat-chunks">0</span>
                </div>
            </div>
            <button class="btn btn-outline" style="font-size: 0.8rem; padding: 6px 10px;" onclick="resetIndex()">Reset FAISS Index</button>
        </div>

        <div style="display: flex; flex-direction: column; flex: 1; min-height: 0;">
            <div class="section-title">Indexed Documents (<span id="stat-doc-count">0</span>)</div>
            <div class="doc-list" id="doc-list">
                <div style="font-size: 0.8rem; color: var(--text-muted); text-align: center; margin-top: 20px;">No documents indexed yet.</div>
            </div>
        </div>
    </aside>

    <main>
        <header>
            <div>
                <h1>Retrieval Augmented Generation Workspace</h1>
                <div style="font-size: 0.8rem; color: var(--text-muted); margin-top: 2px;">Semantic Search & Grounded Generation</div>
            </div>
            <div class="badge" id="model-badge">
                <span style="width: 8px; height: 8px; border-radius: 50%; background: var(--accent);"></span>
                Llama Engine Active
            </div>
        </header>

        <div class="chat-container" id="chat-container">
            <div class="message">
                <div class="avatar assistant">L</div>
                <div class="bubble">
                    Hello! I am your <strong>Llama-powered RAG assistant</strong>.<br><br>
                    1. Upload your documents (<strong>PDF, Word .docx, Plain Text, CSV, or JSON</strong>) using the sidebar.<br>
                    2. I will automatically extract the text, perform <strong>recursive chunking</strong>, and store the embeddings in a <strong>FAISS vector index</strong>.<br>
                    3. Ask any question below to retrieve the relevant context and generate grounded answers with source citations!
                </div>
            </div>
        </div>

        <div class="input-bar-container">
            <form class="input-bar" onsubmit="sendPrompt(event)">
                <input type="text" id="query-input" placeholder="Ask a question about your uploaded documents..." autocomplete="off">
                <button type="submit" id="send-btn">Send</button>
            </form>
        </div>
    </main>

    <script>
        async function fetchStats() {
            try {
                const res = await fetch('/api/stats');
                const data = await res.json();
                document.getElementById('stat-vectors').innerText = data.total_vectors || 0;
                document.getElementById('stat-dim').innerText = data.dimension || '-';
                document.getElementById('stat-chunks').innerText = data.total_chunks || 0;
                document.getElementById('stat-doc-count').innerText = (data.sources || []).length;

                const docList = document.getElementById('doc-list');
                if (!data.sources || data.sources.length === 0) {
                    docList.innerHTML = '<div style="font-size: 0.8rem; color: var(--text-muted); text-align: center; margin-top: 20px;">No documents indexed yet.</div>';
                } else {
                    docList.innerHTML = data.sources.map(s => `
                        <div class="doc-item">
                            <span style="overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 180px;">${s}</span>
                            <span class="doc-badge">Indexed</span>
                        </div>
                    `).join('');
                }
            } catch (err) {
                console.error(err);
            }
        }

        async function uploadFiles(files) {
            if (!files.length) return;
            const formData = new FormData();
            for (let i = 0; i < files.length; i++) {
                formData.append('files', files[i]);
            }

            appendSystemMessage("Uploading and indexing documents into FAISS...");

            try {
                const res = await fetch('/api/upload', {
                    method: 'POST',
                    body: formData
                });
                const result = await res.json();
                appendSystemMessage(`Ingestion complete! Added ${result.chunks_added || 0} chunks across ${result.files_processed || 0} file(s).`);
                fetchStats();
            } catch (err) {
                appendSystemMessage("Error during document upload: " + err.message);
            }
        }

        async function resetIndex() {
            if (!confirm("Are you sure you want to clear the FAISS vector store?")) return;
            await fetch('/api/reset', { method: 'POST' });
            appendSystemMessage("FAISS index has been reset.");
            fetchStats();
        }

        function appendUserMessage(text) {
            const chat = document.getElementById('chat-container');
            const msg = document.createElement('div');
            msg.className = 'message user';
            msg.innerHTML = `
                <div class="avatar user">U</div>
                <div class="bubble">${escapeHtml(text)}</div>
            `;
            chat.appendChild(msg);
            chat.scrollTop = chat.scrollHeight;
        }

        function appendAssistantMessage(data) {
            const chat = document.getElementById('chat-container');
            const msg = document.createElement('div');
            msg.className = 'message';

            let citationsHtml = '';
            if (data.sources && data.sources.length > 0) {
                citationsHtml = '<div class="citations"><strong>Retrieved Sources & Similarity:</strong><br>' +
                    data.sources.map(s => {
                        const loc = s.page ? ` (Page ${s.page})` : (s.row ? ` (Row ${s.row})` : '');
                        return `<span class="citation-tag">📄 ${s.source}${loc} | Score: ${s.score}</span>`;
                    }).join('') +
                    '</div>';
            }

            // Convert newlines in answer to <br>
            const formattedAnswer = data.answer.replace(/\\n/g, '<br>');

            msg.innerHTML = `
                <div class="avatar assistant">L</div>
                <div class="bubble">
                    ${formattedAnswer}
                    ${citationsHtml}
                </div>
            `;
            chat.appendChild(msg);
            chat.scrollTop = chat.scrollHeight;
        }

        function appendSystemMessage(text) {
            const chat = document.getElementById('chat-container');
            const div = document.createElement('div');
            div.style.fontSize = '0.8rem';
            div.style.color = '#94a3b8';
            div.style.textAlign = 'center';
            div.style.margin = '4px 0';
            div.innerText = '• ' + text;
            chat.appendChild(div);
            chat.scrollTop = chat.scrollHeight;
        }

        function escapeHtml(string) {
            return String(string).replace(/[&<>"'`=\\/]/g, function (s) {
                return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;', '/': '&#x2F;', '`': '&#x60;', '=': '&#x3D;'}[s];
            });
        }

        async function sendPrompt(e) {
            e.preventDefault();
            const input = document.getElementById('query-input');
            const text = input.value.trim();
            if (!text) return;

            appendUserMessage(text);
            input.value = '';

            const btn = document.getElementById('send-btn');
            btn.disabled = true;
            btn.innerText = 'Searching...';

            try {
                const res = await fetch('/api/query', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ prompt: text })
                });
                const data = await res.json();
                appendAssistantMessage(data);
            } catch (err) {
                appendAssistantMessage({ answer: "An error occurred while querying the model: " + err.message, sources: [] });
            } finally {
                btn.disabled = false;
                btn.innerText = 'Send';
            }
        }

        fetchStats();
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/stats")
def get_stats():
    return jsonify(pipeline.get_stats())


@app.route("/api/upload", methods=["POST"])
def upload_documents():
    uploaded_files = request.files.getlist("files")
    if not uploaded_files:
        return jsonify({"error": "No files provided"}), 400

    total_chunks = 0
    processed = 0

    for f in uploaded_files:
        if not f.filename:
            continue
        save_path = Path(app.config["UPLOAD_FOLDER"]) / f.filename
        f.save(str(save_path))
        result = pipeline.ingest_file(save_path)
        total_chunks += result.get("chunks_added", 0)
        processed += 1

    return jsonify({
        "status": "success",
        "files_processed": processed,
        "chunks_added": total_chunks
    })


@app.route("/api/query", methods=["POST"])
def query():
    data = request.get_json() or {}
    prompt = data.get("prompt", "").strip()
    top_k = int(data.get("top_k", config.DEFAULT_TOP_K))

    if not prompt:
        return jsonify({"error": "Prompt is required"}), 400

    result = pipeline.query(prompt, top_k=top_k)
    return jsonify(result)


@app.route("/api/reset", methods=["POST"])
def reset():
    pipeline.reset_index()
    # Clean uploads folder
    upload_path = Path(app.config["UPLOAD_FOLDER"])
    if upload_path.exists():
        for item in upload_path.glob("*"):
            if item.is_file():
                item.unlink()
    return jsonify({"status": "success", "message": "Index and uploaded files cleared."})


if __name__ == "__main__":
    print(f"Starting FAISS + Llama RAG Web Server on http://{config.SERVER_HOST}:{config.SERVER_PORT}")
    app.run(host=config.SERVER_HOST, port=config.SERVER_PORT, debug=False)
