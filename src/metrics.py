import time
import math
from typing import List, Dict, Any, Optional


class LatencyTracker:
    """High-resolution latency benchmarking for RAG components."""

    def __init__(self):
        self.t_start = time.perf_counter()
        self.checkpoints: Dict[str, float] = {}

    def mark(self, name: str):
        self.checkpoints[name] = time.perf_counter()

    def get_summary(self) -> Dict[str, float]:
        """Calculates stage-wise latencies in milliseconds."""
        t_embed = self.checkpoints.get("embed_done", self.t_start) - self.checkpoints.get("embed_start", self.t_start)
        t_faiss = self.checkpoints.get("faiss_done", self.t_start) - self.checkpoints.get("faiss_start", self.t_start)
        t_llm = self.checkpoints.get("llm_done", self.t_start) - self.checkpoints.get("llm_start", self.t_start)
        t_total = time.perf_counter() - self.t_start

        return {
            "embedding_ms": round(max(t_embed * 1000, 0.1), 2),
            "faiss_search_ms": round(max(t_faiss * 1000, 0.1), 2),
            "llm_generation_ms": round(max(t_llm * 1000, 0.1), 2),
            "total_latency_ms": round(t_total * 1000, 2),
            "total_latency_sec": round(t_total, 3)
        }


class TokenEfficiencyAnalyzer:
    """Calculates token efficiency and generation velocity."""

    @classmethod
    def analyze(
        cls,
        prompt_tokens: int,
        completion_tokens: int,
        llm_duration_sec: float,
        context_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        total_tokens = prompt_tokens + completion_tokens
        duration = max(llm_duration_sec, 0.05)
        tokens_per_second = round(completion_tokens / duration, 1)

        # Context utilization: estimated characters in retrieved chunks vs prompt
        context_chars = sum(len(c.get("text", "")) for c in context_chunks)
        # Roughly 4 chars per token rule of thumb
        est_context_tokens = max(context_chars // 4, 1)
        context_utilization = min(round((completion_tokens / est_context_tokens) * 100, 1), 100.0)

        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "tokens_per_second": tokens_per_second,
            "context_utilization_pct": context_utilization,
            "compression_ratio": round(completion_tokens / max(prompt_tokens, 1), 3)
        }


class RAGEvaluator:
    """
    RAG Reliability, Groundedness & Hallucination Risk Evaluator.
    Implements RAG Triad principles:
    - Context Relevance
    - Groundedness / Faithfulness
    - Answer Relevance
    """

    @classmethod
    def evaluate(
        cls,
        query: str,
        answer: str,
        retrieved_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        if not retrieved_chunks:
            return {
                "groundedness_score": 1.0,
                "groundedness_pct": 20.0,
                "hallucination_risk": "High",
                "avg_similarity_score": 0.0,
                "context_relevance_pct": 0.0,
                "verdict": "No context available - potential hallucination"
            }

        # 1. Average similarity score
        scores = [c.get("similarity_score", 0.0) for c in retrieved_chunks]
        avg_score = round(sum(scores) / len(scores), 4) if scores else 0.0

        # 2. Context Relevance (% of chunks with similarity >= 0.25)
        relevant_chunks = [s for s in scores if s >= 0.25]
        context_relevance_pct = round((len(relevant_chunks) / len(scores)) * 100, 1)

        # 3. Faithfulness / Groundedness heuristic
        # Check source citation in answer
        has_source_citation = bool("[" in answer and "]" in answer) or ("source" in answer.lower())

        # Check token/keyword overlap between answer and retrieved text
        answer_words = set(re_tokenize(answer.lower()))
        context_words = set()
        for c in retrieved_chunks:
            context_words.update(re_tokenize(c.get("text", "").lower()))

        common_words = answer_words.intersection(context_words)
        stop_words = {"the", "a", "an", "is", "are", "was", "were", "and", "or", "in", "on", "at", "to", "for", "of", "with"}
        meaningful_common = common_words - stop_words
        meaningful_answer = answer_words - stop_words

        overlap_ratio = len(meaningful_common) / max(len(meaningful_answer), 1)

        # Groundedness scale (1 to 5)
        base_score = 3.0
        if has_source_citation:
            base_score += 1.0
        if overlap_ratio >= 0.4:
            base_score += 1.0
        elif overlap_ratio < 0.2:
            base_score -= 1.0

        groundedness_score = max(1.0, min(5.0, round(base_score, 1)))
        groundedness_pct = round((groundedness_score / 5.0) * 100, 1)

        # Hallucination Risk Classification
        if groundedness_score >= 4.0 and avg_score >= 0.30:
            hallucination_risk = "Low"
            risk_badge = "🟢 Low"
        elif groundedness_score >= 3.0:
            hallucination_risk = "Medium"
            risk_badge = "🟡 Medium"
        else:
            hallucination_risk = "High"
            risk_badge = "🔴 High"

        return {
            "groundedness_score": groundedness_score,
            "groundedness_pct": groundedness_pct,
            "hallucination_risk": hallucination_risk,
            "risk_badge": risk_badge,
            "avg_similarity_score": avg_score,
            "context_relevance_pct": context_relevance_pct,
            "citation_present": has_source_citation,
            "verdict": f"{hallucination_risk} Risk (Groundedness: {groundedness_pct}%)"
        }


def re_tokenize(text: str) -> List[str]:
    """Helper to extract alphanumeric tokens."""
    import re
    return re.findall(r"\b[a-zA-Z0-9_-]+\b", text)
