import hashlib
import numpy as np
from typing import List, Optional

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False


class BaseEmbeddingModel:
    """Abstract base class for text embeddings."""
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, query: str) -> np.ndarray:
        raise NotImplementedError

    @property
    def dimension(self) -> int:
        raise NotImplementedError


class SentenceTransformerEmbedder(BaseEmbeddingModel):
    """Local embedding model powered by SentenceTransformers (e.g. all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        if not HAS_SENTENCE_TRANSFORMERS:
            raise ImportError(
                "sentence-transformers is not installed. Install via: pip install sentence-transformers"
            )
        print(f"[Embedder] Loading SentenceTransformer: {model_name}...")
        self.model = SentenceTransformer(model_name)
        try:
            self._dim = self.model.get_embedding_dimension()
        except AttributeError:
            self._dim = self.model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        # Normalize for cosine similarity in FAISS
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (embeddings / norms).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        embedding = self.model.encode([query], convert_to_numpy=True, show_progress_bar=False)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding.astype(np.float32)

    @property
    def dimension(self) -> int:
        return self._dim


class LightweightHashingEmbedder(BaseEmbeddingModel):
    """
    Ultra-fast, zero-dependency embedding model based on n-gram token hashing & TF-IDF weighting.
    Guarantees that the RAG pipeline works immediately anywhere with zero external weight downloads.
    """

    def __init__(self, dimension: int = 384):
        self._dim = dimension
        print(f"[Embedder] Initialized zero-dependency LightweightHashingEmbedder (dim={self._dim})")

    def _hash_token(self, token: str) -> int:
        h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
        return h % self._dim

    def _embed_single(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = text.lower().replace("\n", " ").split()
        if not tokens:
            return vec

        # Unigrams & Bigrams
        for i, token in enumerate(tokens):
            clean = "".join(c for c in token if c.isalnum())
            if clean:
                idx = self._hash_token(clean)
                vec[idx] += 1.0
            if i < len(tokens) - 1:
                bigram = f"{token}_{tokens[i+1]}"
                idx2 = self._hash_token(bigram)
                vec[idx2] += 0.5

        # Subword 3-grams
        for token in tokens:
            if len(token) >= 3:
                for j in range(len(token) - 2):
                    sub = token[j:j+3]
                    idx3 = self._hash_token(sub)
                    vec[idx3] += 0.25

        # L2 normalize
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        matrix = np.array([self._embed_single(t) for t in texts], dtype=np.float32)
        return matrix

    def embed_query(self, query: str) -> np.ndarray:
        vec = self._embed_single(query)
        return np.expand_dims(vec, axis=0)

    @property
    def dimension(self) -> int:
        return self._dim


def get_embedder(model_name: Optional[str] = None) -> BaseEmbeddingModel:
    """
    Factory function returning the best available embedder.
    Prefers SentenceTransformer if installed and available, otherwise uses LightweightHashingEmbedder.
    """
    if HAS_SENTENCE_TRANSFORMERS:
        try:
            return SentenceTransformerEmbedder(model_name or "all-MiniLM-L6-v2")
        except Exception as e:
            print(f"[Embedder] SentenceTransformer load failed: {e}. Falling back to LightweightHashingEmbedder.")
            return LightweightHashingEmbedder()
    else:
        return LightweightHashingEmbedder()
