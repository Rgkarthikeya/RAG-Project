from pathlib import Path
from typing import List, Dict, Any, Optional

from src import config
from src.loaders import MultiDocLoader, Document
from src.chunker import RecursiveTextChunker, TextChunk
from src.embeddings import get_embedder, BaseEmbeddingModel
from src.vector_store import FAISSVectorStore
from src.llm import get_llama_client, BaseLlamaClient


class RAGPipeline:
    """
    End-to-End RAG Pipeline Orchestrator:
    1. Multi-doc ingestion (.pdf, .docx, .txt, .md, .csv, .json)
    2. Recursive context-aware chunking
    3. Vector embedding generation
    4. FAISS vector storage & persistence
    5. Cosine similarity search retrieval
    6. Llama LLM synthesis & citation answering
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
        self.llm_client: BaseLlamaClient = get_llama_client(provider=llm_provider)

        # Attempt to load existing index
        if (self.index_dir / FAISSVectorStore.INDEX_FILENAME).exists():
            self.vector_store.load(self.index_dir)

    def ingest_file(self, file_path: str | Path, auto_save: bool = True) -> Dict[str, Any]:
        """Ingests a single file, chunks it, embeds it, and updates the FAISS index."""
        path = Path(file_path)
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
        print(f"[RAG] Loading directory: {dir_path}...")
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
        Executes similarity search on the prompt and generates an answer via the Llama model.
        """
        if not prompt or not prompt.strip():
            return {"error": "Prompt cannot be empty."}

        # Step 1: FAISS Similarity Search
        retrieved_chunks = self.vector_store.similarity_search(
            query=prompt,
            embedder=self.embedder,
            top_k=top_k,
            score_threshold=score_threshold
        )

        # Step 2: Undergoes through Llama model
        llm_response = self.llm_client.generate_answer(query=prompt, context_chunks=retrieved_chunks)

        return {
            "query": prompt,
            "answer": llm_response.get("answer", ""),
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
            "context_chunks": retrieved_chunks
        }

    def get_stats(self) -> Dict[str, Any]:
        return self.vector_store.get_stats()

    def reset_index(self):
        self.vector_store.clear()
        for f in self.index_dir.glob("*"):
            if f.is_file():
                f.unlink()
