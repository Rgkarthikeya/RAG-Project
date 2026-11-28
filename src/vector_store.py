import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import faiss
import numpy as np

from src.chunker import TextChunk
from src.embeddings import BaseEmbeddingModel


class FAISSVectorStore:
    """
    Manages FAISS index creation, vector storage, persistence, and cosine similarity search.
    """

    INDEX_FILENAME = "index.faiss"
    METADATA_FILENAME = "metadata.json"

    def __init__(self, index_dir: Optional[str | Path] = None):
        self.index_dir = Path(index_dir) if index_dir else None
        self.index: Optional[faiss.Index] = None
        self.dimension: Optional[int] = None
        self.chunks: List[Dict[str, Any]] = []

    def build_index(self, chunks: List[TextChunk], embedder: BaseEmbeddingModel) -> int:
        """Embeds all chunks and creates a new FAISS Flat Inner-Product index (Cosine similarity)."""
        if not chunks:
            raise ValueError("No chunks provided to build vector index.")

        print(f"[FAISS] Embedding {len(chunks)} text chunks...")
        texts = [c.text for c in chunks]
        embeddings = embedder.embed_texts(texts)

        num_vectors, dim = embeddings.shape
        self.dimension = dim

        # Use IndexFlatIP for cosine similarity on normalized vectors
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        self.chunks = [c.to_dict() for c in chunks]
        print(f"[FAISS] Created index with {num_vectors} vectors (dim={dim}).")
        return num_vectors

    def add_chunks(self, new_chunks: List[TextChunk], embedder: BaseEmbeddingModel) -> int:
        """Adds new chunks to an existing FAISS index or creates one if empty."""
        if not new_chunks:
            return 0

        if self.index is None:
            return self.build_index(new_chunks, embedder)

        texts = [c.text for c in new_chunks]
        embeddings = embedder.embed_texts(texts)

        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Dimension mismatch: new embeddings have dim={embeddings.shape[1]}, "
                f"but existing index has dim={self.dimension}"
            )

        self.index.add(embeddings)
        self.chunks.extend([c.to_dict() for c in new_chunks])
        print(f"[FAISS] Added {len(new_chunks)} chunks to index. Total chunks: {len(self.chunks)}.")
        return len(new_chunks)

    def similarity_search(
        self,
        query: str,
        embedder: BaseEmbeddingModel,
        top_k: int = 4,
        score_threshold: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Performs vector similarity search against the FAISS index.
        Returns the top-k most relevant chunks sorted by similarity score.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        # Embed query
        query_vec = embedder.embed_query(query)
        if query_vec.shape[1] != self.dimension:
            raise ValueError(
                f"Query vector dimension ({query_vec.shape[1]}) does not match index dimension ({self.dimension})"
            )

        actual_k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vec, actual_k)

        results: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            if float(score) >= score_threshold:
                chunk_data = dict(self.chunks[idx])
                chunk_data["similarity_score"] = round(float(score), 4)
                results.append(chunk_data)

        return results

    def save(self, target_dir: Optional[str | Path] = None) -> Path:
        """Persists the FAISS index and chunk metadata to disk."""
        save_path = Path(target_dir or self.index_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        if self.index is None:
            raise ValueError("No FAISS index to save.")

        index_file = save_path / self.INDEX_FILENAME
        metadata_file = save_path / self.METADATA_FILENAME

        faiss.write_index(self.index, str(index_file))

        meta_payload = {
            "dimension": self.dimension,
            "total_vectors": self.index.ntotal,
            "chunks": self.chunks
        }
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(meta_payload, f, indent=2)

        print(f"[FAISS] Successfully saved index and metadata to {save_path.resolve()}")
        return save_path

    def load(self, source_dir: Optional[str | Path] = None) -> bool:
        """Loads the FAISS index and chunk metadata from disk."""
        load_path = Path(source_dir or self.index_dir)
        index_file = load_path / self.INDEX_FILENAME
        metadata_file = load_path / self.METADATA_FILENAME

        if not index_file.exists() or not metadata_file.exists():
            return False

        self.index = faiss.read_index(str(index_file))
        with open(metadata_file, "r", encoding="utf-8") as f:
            meta_payload = json.load(f)

        self.dimension = meta_payload.get("dimension", self.index.d)
        self.chunks = meta_payload.get("chunks", [])
        print(f"[FAISS] Loaded index from {load_path} with {self.index.ntotal} vectors.")
        return True

    def clear(self):
        """Clears the in-memory index and chunks."""
        self.index = None
        self.dimension = None
        self.chunks = []

    def get_stats(self) -> Dict[str, Any]:
        """Returns statistics about the current index."""
        if self.index is None:
            return {"status": "empty", "total_vectors": 0, "sources": []}

        sources = list({c["metadata"].get("source", "unknown") for c in self.chunks})
        doc_types = list({c["metadata"].get("doc_type", "unknown") for c in self.chunks})
        return {
            "status": "ready",
            "total_vectors": self.index.ntotal,
            "dimension": self.dimension,
            "total_chunks": len(self.chunks),
            "sources": sources,
            "doc_types": doc_types
        }
