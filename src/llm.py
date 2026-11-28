import json
import os
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional

try:
    from groq import Groq
    HAS_GROQ = True
except ImportError:
    HAS_GROQ = False


RAG_SYSTEM_PROMPT = """You are an accurate, helpful AI Assistant powered by the Llama family of models.
You answer user questions based strictly on the provided Context excerpts extracted from their documents.

Rules:
1. Base your answer ONLY on the provided Context. Do NOT invent facts or extrapolate beyond what is stated.
2. If the context does not contain enough information to answer the question, clearly state:
   "I cannot find sufficient information in the uploaded documents to answer this question."
3. Cite the document source and page/row where the information was found (e.g. [Source: report.pdf, Page 2]).
4. Keep your answer concise, well-structured, and formatted in clean markdown.
"""


def format_rag_prompt(query: str, context_chunks: List[Dict[str, Any]]) -> str:
    """Combines retrieved context chunks and user question into a structured prompt."""
    if not context_chunks:
        context_str = "No relevant context found in documents."
    else:
        formatted_pieces = []
        for i, chunk in enumerate(context_chunks, 1):
            source = chunk.get("metadata", {}).get("source", "Unknown Document")
            page = chunk.get("metadata", {}).get("page")
            row = chunk.get("metadata", {}).get("row")
            loc = f", Page {page}" if page else (f", Row {row}" if row else "")
            score = chunk.get("similarity_score", "N/A")
            
            header = f"--- [Exceprt {i}] Source: {source}{loc} (Similarity: {score}) ---"
            formatted_pieces.append(f"{header}\n{chunk['text']}")
        context_str = "\n\n".join(formatted_pieces)

    return f"""Context from indexed documents:
{context_str}

User Question: {query}

Answer:"""


class BaseLlamaClient:
    def generate_answer(self, query: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        raise NotImplementedError


class GroqLlamaClient(BaseLlamaClient):
    """Llama model inference via the Groq Cloud API."""

    def __init__(self, api_key: Optional[str] = None, model: str = "llama-3.3-70b-versatile"):
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.model = model
        if not self.api_key:
            raise ValueError(
                "Groq API key not found. Please set GROQ_API_KEY in your .env file or environment."
            )
        if not HAS_GROQ:
            raise ImportError("groq package is not installed. Run: pip install groq")
        self.client = Groq(api_key=self.api_key)

    def generate_answer(self, query: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        user_content = format_rag_prompt(query, context_chunks)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_content}
            ],
            temperature=0.1,
            max_tokens=1024
        )
        answer = response.choices[0].message.content
        return {
            "answer": answer,
            "model": self.model,
            "provider": "Groq",
            "context_used": context_chunks
        }


class OllamaLlamaClient(BaseLlamaClient):
    """Local Llama model inference via Ollama (e.g. llama3.2, llama3.1)."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2"):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate_answer(self, query: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        prompt = format_rag_prompt(query, context_chunks)
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": RAG_SYSTEM_PROMPT,
            "stream": False,
            "options": {"temperature": 0.1}
        }
        url = f"{self.base_url}/api/generate"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))
                return {
                    "answer": result.get("response", ""),
                    "model": self.model,
                    "provider": "Ollama (Local)",
                    "context_used": context_chunks
                }
        except urllib.error.URLError as e:
            raise ConnectionError(
                f"Could not connect to Ollama at {self.base_url}. Make sure Ollama is running (`ollama serve`). Error: {e}"
            )


class LocalDirectSynthesisClient(BaseLlamaClient):
    """
    Direct extractive synthesizer for offline environments where neither Groq API key nor Ollama is active yet.
    Summarizes the top matching excerpts directly and provides configuration guidance.
    """

    def __init__(self, model_name: str = "Llama (Offline Fallback)"):
        self.model_name = model_name

    def generate_answer(self, query: str, context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not context_chunks:
            return {
                "answer": "No relevant excerpts were found in the uploaded documents for your query.",
                "model": self.model_name,
                "provider": "Extractive Synthesis",
                "context_used": []
            }

        top_chunk = context_chunks[0]
        src = top_chunk.get("metadata", {}).get("source", "doc")
        score = top_chunk.get("similarity_score", "N/A")
        
        answer_parts = [
            f"**Retrieved Answer from `{src}`** (FAISS Similarity Score: `{score}`):\n",
            f"> {top_chunk['text']}\n"
        ]
        
        if len(context_chunks) > 1:
            answer_parts.append("\n**Additional Supporting Context:**")
            for idx, c in enumerate(context_chunks[1:], 2):
                s = c.get("metadata", {}).get("source", "doc")
                sc = c.get("similarity_score", "N/A")
                answer_parts.append(f"- **Excerpt {idx}** from `{s}` (Score: {sc}):\n  _{c['text'][:200]}..._")

        answer_parts.append(
            "\n\n*(Note: To enable full generative Llama reasoning, provide a free `GROQ_API_KEY` in `.env` or start Ollama with `ollama run llama3.2`)*"
        )

        return {
            "answer": "\n".join(answer_parts),
            "model": self.model_name,
            "provider": "Extractive Synthesis",
            "context_used": context_chunks
        }


def get_llama_client(
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None
) -> BaseLlamaClient:
    """Factory function to instantiate the best available Llama client."""
    provider = (provider or os.getenv("LLM_PROVIDER", "auto")).lower()
    groq_key = api_key or os.getenv("GROQ_API_KEY", "")

    if provider == "groq" or (provider == "auto" and groq_key):
        if groq_key:
            return GroqLlamaClient(api_key=groq_key, model=model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))
        else:
            print("[LLM] GROQ_API_KEY is not set. Trying Ollama or Fallback...")

    if provider in {"ollama", "local", "auto"}:
        # Test if Ollama is reachable
        try:
            req = urllib.request.Request("http://localhost:11434/api/tags")
            with urllib.request.urlopen(req, timeout=1) as resp:
                if resp.status == 200:
                    return OllamaLlamaClient(model=model or os.getenv("OLLAMA_MODEL", "llama3.2"))
        except Exception:
            pass

    return LocalDirectSynthesisClient()
