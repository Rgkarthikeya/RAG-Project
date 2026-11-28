import time
from pathlib import Path
from typing import List, Dict, Any, Optional

from src import config
from src.loaders import MultiDocLoader, Document
from src.chunker import RecursiveTextChunker, TextChunk
from src.embeddings import get_embedder, BaseEmbeddingModel
from src.vector_store import FAISSVectorStore
from src.llm import get_llama_client, BaseLlamaClient
from src.security import SecurityManager
from src.metrics import LatencyTracker, TokenEfficiencyAnalyzer, RAGEvaluator


class RAGPipeline:
    """
    Production-grade RAG Pipeline with:
    - Multi-document ingestion (.pdf, .docx, .txt, .md, .csv, .json)
    - Recursive chunking & FAISS cosine similarity retrieval
    - High-resolution Latency Tracking (Embed, FAISS, LLM, Total)
    - Token Efficiency & Velocity Analyzer
    - RAG Triad Reliability & Groundedness Evaluator
    - Prompt Injection & File Security Guardrails
    """

    def __init__(
        self,
        index_dir: Optional[str | Path] = None,
        chunk_size: int = config.DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = config.DEFAULT_CHUNK_OVERLAP,
        embedding_model: Optional[str] = None,
        llm_provider: Optional[str] = None
    ):
        self.index_dir = Path(index_dir or config.INDEX_DIR)
        self.chunker = RecursiveTextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedder: BaseEmbeddingModel = get_embedder(embedding_model or config.EMBEDDING_MODEL_NAME)
        self.vector_store = FAISSVectorStore(index_dir=self.index_dir)
        self._llm_provider = llm_provider
        self._llm_model: Optional[str] = None  # tracks model override from UI

        # Lazy LLM client — resolved fresh on each query to pick up runtime secrets
        self._llm_client_cache: Optional[BaseLlamaClient] = None

        # Attempt to load existing index
        if (self.index_dir / FAISSVectorStore.INDEX_FILENAME).exists():
            self.vector_store.load(self.index_dir)

    @property
    def llm_client(self) -> BaseLlamaClient:
        """
        Lazily resolves the LLM client on every access so that runtime secrets
        (e.g. GROQ_API_KEY added after app start) are always picked up.
        Re-creates the client only when the provider/model changes or the
        current client is a no-key fallback.
        """
        from src.llm import LocalDirectSynthesisClient, get_secret
        is_fallback = isinstance(self._llm_client_cache, LocalDirectSynthesisClient)
        key_now_available = bool(get_secret("GROQ_API_KEY", ""))

        if self._llm_client_cache is None or (is_fallback and key_now_available):
            self._llm_client_cache = get_llama_client(
                provider=self._llm_provider,
                model=self._llm_model
            )
        return self._llm_client_cache

    @llm_client.setter
    def llm_client(self, client: BaseLlamaClient):
        self._llm_client_cache = client

    def set_model(self, model_name: str):
        """Update the model and force client re-creation next access."""
        self._llm_model = model_name
        if hasattr(self._llm_client_cache, "model"):
            self._llm_client_cache.model = model_name
        else:
            self._llm_client_cache = None  # force refresh

    def ingest_file(self, file_path: str | Path, auto_save: bool = True) -> Dict[str, Any]:
        """Validates security and ingests a single file into FAISS."""
        path = Path(file_path)
        
        # 1. Security check
        val = SecurityManager.validate_upload(path)
        if not val["valid"]:
            return {"status": "error", "message": val["error"], "chunks": 0}

        print(f"[RAG] Loading document: {path.name}...")
        docs = MultiDocLoader.load_file(path)
        if not docs:
            return {"status": "warning", "message": f"No extractable text in {path.name}", "chunks": 0}

        chunks = self.chunker.chunk_documents(docs)
        print(f"[RAG] Created {len(chunks)} chunks from {path.name}.")

        self.vector_store.add_chunks(chunks, self.embedder)

        if auto_save:
            self.vector_store.save(self.index_dir)

        return {
            "status": "success",
            "file": path.name,
            "doc_count": len(docs),
            "chunks_added": len(chunks),
            "total_vectors": self.vector_store.get_stats().get("total_vectors", 0)
        }

    def ingest_directory(self, dir_path: str | Path, auto_save: bool = True) -> Dict[str, Any]:
        """Ingests all supported documents in a directory."""
        dir_path = Path(dir_path)
        docs = MultiDocLoader.load_directory(dir_path)
        if not docs:
            return {"status": "warning", "message": f"No supported documents found in {dir_path}", "chunks": 0}

        chunks = self.chunker.chunk_documents(docs)
        self.vector_store.add_chunks(chunks, self.embedder)

        if auto_save:
            self.vector_store.save(self.index_dir)

        return {
            "status": "success",
            "directory": str(dir_path),
            "docs_loaded": len(docs),
            "chunks_added": len(chunks),
            "total_vectors": self.vector_store.get_stats().get("total_vectors", 0)
        }

    def query(
        self,
        prompt: str,
        top_k: int = config.DEFAULT_TOP_K,
        score_threshold: float = config.SIMILARITY_THRESHOLD
    ) -> Dict[str, Any]:
        """
        Executes full RAG query with Latency, Token Efficiency, Evaluation, and Security metrics.
        """
        if not prompt or not prompt.strip():
            return {"error": "Prompt cannot be empty."}

        # Step 0: Security Inspection
        sec_report = SecurityManager.inspect_prompt(prompt)
        if not sec_report["is_safe"]:
            return {
                "query": prompt,
                "answer": "⚠️ **Security Alert:** Your input triggered prompt injection safety guardrails. Request halted.",
                "security": sec_report,
                "latency": {"total_latency_ms": 0.5},
                "tokens": {"total_tokens": 0},
                "evaluation": {"groundedness_score": 0.0, "hallucination_risk": "N/A"}
            }

        safe_prompt = sec_report["sanitized_prompt"]
        tracker = LatencyTracker()

        # Step 1: Retrieval (Embedding + FAISS Search)
        tracker.mark("embed_start")
        _ = self.embedder.embed_query(safe_prompt)
        tracker.mark("embed_done")

        tracker.mark("faiss_start")
        retrieved_chunks = self.vector_store.similarity_search(
            query=safe_prompt,
            embedder=self.embedder,
            top_k=top_k,
            score_threshold=score_threshold
        )
        tracker.mark("faiss_done")

        # Step 2: LLM Generation
        tracker.mark("llm_start")
        llm_response = self.llm_client.generate_answer(query=safe_prompt, context_chunks=retrieved_chunks)
        tracker.mark("llm_done")

        answer_text = llm_response.get("answer", "")
        token_usage = llm_response.get("token_usage", {})
        latency_summary = tracker.get_summary()

        # Step 3: Token Efficiency Calculation
        llm_sec = latency_summary["llm_generation_ms"] / 1000.0
        token_metrics = TokenEfficiencyAnalyzer.analyze(
            prompt_tokens=token_usage.get("prompt_tokens", len(safe_prompt) // 4),
            completion_tokens=token_usage.get("completion_tokens", len(answer_text) // 4),
            llm_duration_sec=llm_sec,
            context_chunks=retrieved_chunks
        )

        # Step 4: Reliability & Groundedness Evaluation
        eval_metrics = RAGEvaluator.evaluate(
            query=safe_prompt,
            answer=answer_text,
            retrieved_chunks=retrieved_chunks
        )

        return {
            "query": prompt,
            "answer": answer_text,
            "model": llm_response.get("model", ""),
            "provider": llm_response.get("provider", ""),
            "chunks_retrieved": len(retrieved_chunks),
            "sources": [
                {
                    "source": c.get("metadata", {}).get("source", "unknown"),
                    "page": c.get("metadata", {}).get("page"),
                    "row": c.get("metadata", {}).get("row"),
                    "score": c.get("similarity_score"),
                    "chunk_id": c.get("chunk_id"),
                    "text_preview": c.get("text", "")[:180] + ("..." if len(c.get("text", "")) > 180 else "")
                }
                for c in retrieved_chunks
            ],
            "context_chunks": retrieved_chunks,
            # Production telemetry
            "latency": latency_summary,
            "tokens": token_metrics,
            "evaluation": eval_metrics,
            "security": sec_report
        }

    def get_stats(self) -> Dict[str, Any]:
        return self.vector_store.get_stats()

    def reset_index(self):
        self.vector_store.clear()
        for f in self.index_dir.glob("*"):
            if f.is_file():
                f.unlink()
