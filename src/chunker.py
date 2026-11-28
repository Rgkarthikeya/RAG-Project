import re
from typing import List, Dict, Any, Optional
from src.loaders import Document


class TextChunk:
    """Represents a chunk of text with its metadata."""
    def __init__(self, text: str, metadata: Dict[str, Any], chunk_id: str):
        self.text = text.strip()
        self.metadata = metadata
        self.chunk_id = chunk_id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "metadata": self.metadata
        }

    def __repr__(self):
        source = self.metadata.get("source", "unknown")
        return f"<TextChunk id='{self.chunk_id}' source='{source}' chars={len(self.text)}>"


class RecursiveTextChunker:
    """
    Splits text recursively by separators to preserve semantic context.
    Default hierarchy: double-newline -> newline -> sentence -> word -> character.
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 600,
        chunk_overlap: int = 100,
        separators: Optional[List[str]] = None
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS

    def chunk_document(self, doc: Document) -> List[TextChunk]:
        """Splits a single Document into multiple TextChunks with inherited metadata."""
        raw_text = doc.text
        if not raw_text:
            return []

        raw_chunks = self._split_text(raw_text, self.separators)
        chunks: List[TextChunk] = []

        source_name = doc.metadata.get("source", "doc")
        # Sanitize source name for chunk id
        clean_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", source_name)

        for idx, text in enumerate(raw_chunks):
            chunk_metadata = dict(doc.metadata)
            chunk_metadata["chunk_index"] = idx
            chunk_metadata["total_chunks"] = len(raw_chunks)
            chunk_metadata["char_count"] = len(text)
            
            chunk_id = f"{clean_name}_chunk_{idx}"
            chunks.append(TextChunk(text=text, metadata=chunk_metadata, chunk_id=chunk_id))

        return chunks

    def chunk_documents(self, documents: List[Document]) -> List[TextChunk]:
        """Splits a list of Documents into TextChunks."""
        all_chunks: List[TextChunk] = []
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        return all_chunks

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        final_chunks: List[str] = []

        # Find the highest level separator present in text
        separator = separators[-1]
        for s in separators:
            if s == "" or s in text:
                separator = s
                break

        # Split using the chosen separator
        splits = text.split(separator) if separator != "" else list(text)

        current_doc: List[str] = []
        current_len = 0

        for piece in splits:
            piece_len = len(piece) + (len(separator) if current_doc else 0)

            if current_len + piece_len <= self.chunk_size:
                current_doc.append(piece)
                current_len += piece_len
            else:
                if current_doc:
                    combined = separator.join(current_doc).strip()
                    if combined:
                        final_chunks.append(combined)
                    
                    # Overlap handling
                    while current_doc and current_len > self.chunk_overlap:
                        removed = current_doc.pop(0)
                        current_len -= len(removed) + len(separator)

                # If a single piece is bigger than chunk_size, recurse on remaining separators
                if len(piece) > self.chunk_size:
                    rem_separators = separators[separators.index(separator) + 1 :]
                    if rem_separators:
                        sub_chunks = self._split_text(piece, rem_separators)
                        final_chunks.extend(sub_chunks)
                    else:
                        final_chunks.append(piece[: self.chunk_size])
                else:
                    current_doc.append(piece)
                    current_len += len(piece)

        if current_doc:
            combined = separator.join(current_doc).strip()
            if combined:
                final_chunks.append(combined)

        return final_chunks
