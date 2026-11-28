import csv
import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    import docx
except ImportError:
    docx = None


class Document:
    """Represents a loaded piece of text with metadata."""
    def __init__(self, text: str, metadata: Optional[Dict[str, Any]] = None):
        self.text = text.strip()
        self.metadata = metadata or {}

    def __repr__(self):
        source = self.metadata.get("source", "unknown")
        return f"<Document source='{source}' length={len(self.text)}>"


class MultiDocLoader:
    """
    Multi-format document loader supporting:
    - PDF (.pdf)
    - Word Documents (.docx)
    - Plain text & Markdown (.txt, .md)
    - CSV (.csv)
    - JSON (.json)
    """

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv", ".json"}

    @classmethod
    def load_file(cls, file_path: str | Path) -> List[Document]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        ext = path.suffix.lower()
        if ext == ".pdf":
            return cls._load_pdf(path)
        elif ext == ".docx":
            return cls._load_docx(path)
        elif ext in {".txt", ".md"}:
            return cls._load_text(path)
        elif ext == ".csv":
            return cls._load_csv(path)
        elif ext == ".json":
            return cls._load_json(path)
        else:
            raise ValueError(
                f"Unsupported file format '{ext}'. Supported formats: {cls.SUPPORTED_EXTENSIONS}"
            )

    @classmethod
    def load_directory(cls, directory_path: str | Path) -> List[Document]:
        dir_path = Path(directory_path)
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Directory not found: {dir_path}")

        documents: List[Document] = []
        for file_path in dir_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in cls.SUPPORTED_EXTENSIONS:
                try:
                    docs = cls.load_file(file_path)
                    documents.extend(docs)
                except Exception as e:
                    print(f"Warning: Failed to load {file_path.name}: {e}")
        return documents

    @classmethod
    def _load_pdf(cls, path: Path) -> List[Document]:
        if PdfReader is None:
            raise ImportError("pypdf is required to load PDF files. Run: pip install pypdf")

        reader = PdfReader(str(path))
        documents = []
        for page_idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                documents.append(
                    Document(
                        text=text,
                        metadata={
                            "source": path.name,
                            "path": str(path.resolve()),
                            "doc_type": "pdf",
                            "page": page_idx + 1,
                            "total_pages": len(reader.pages)
                        }
                    )
                )
        return documents

    @classmethod
    def _load_docx(cls, path: Path) -> List[Document]:
        if docx is None:
            raise ImportError("python-docx is required to load DOCX files. Run: pip install python-docx")

        doc = docx.Document(str(path))
        full_text = []

        # Extract paragraphs
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text.strip())

        # Extract tables
        for table_idx, table in enumerate(doc.tables):
            table_rows = []
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    table_rows.append(" | ".join(cells))
            if table_rows:
                full_text.append(f"[Table {table_idx + 1}]\n" + "\n".join(table_rows))

        combined_text = "\n\n".join(full_text)
        if not combined_text:
            return []

        return [
            Document(
                text=combined_text,
                metadata={
                    "source": path.name,
                    "path": str(path.resolve()),
                    "doc_type": "docx"
                }
            )
        ]

    @classmethod
    def _load_text(cls, path: Path) -> List[Document]:
        # Try UTF-8 first, fallback to latin-1
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
        except UnicodeDecodeError:
            with open(path, "r", encoding="latin-1") as f:
                content = f.read()

        if not content.strip():
            return []

        return [
            Document(
                text=content,
                metadata={
                    "source": path.name,
                    "path": str(path.resolve()),
                    "doc_type": "markdown" if path.suffix.lower() == ".md" else "text"
                }
            )
        ]

    @classmethod
    def _load_csv(cls, path: Path) -> List[Document]:
        documents = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row_idx, row in enumerate(reader):
                    # Format as key: value lines
                    row_text = ", ".join(f"{k}: {v}" for k, v in row.items() if v)
                    if row_text.strip():
                        documents.append(
                            Document(
                                text=row_text,
                                metadata={
                                    "source": path.name,
                                    "path": str(path.resolve()),
                                    "doc_type": "csv",
                                    "row": row_idx + 1
                                }
                            )
                        )
        except UnicodeDecodeError:
            with open(path, "r", encoding="latin-1") as f:
                reader = csv.DictReader(f)
                for row_idx, row in enumerate(reader):
                    row_text = ", ".join(f"{k}: {v}" for k, v in row.items() if v)
                    if row_text.strip():
                        documents.append(
                            Document(
                                text=row_text,
                                metadata={
                                    "source": path.name,
                                    "path": str(path.resolve()),
                                    "doc_type": "csv",
                                    "row": row_idx + 1
                                }
                            )
                        )
        return documents

    @classmethod
    def _load_json(cls, path: Path) -> List[Document]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        documents = []
        if isinstance(data, list):
            for idx, item in enumerate(data):
                text = json.dumps(item, indent=2) if isinstance(item, (dict, list)) else str(item)
                documents.append(
                    Document(
                        text=text,
                        metadata={
                            "source": path.name,
                            "path": str(path.resolve()),
                            "doc_type": "json",
                            "item_index": idx
                        }
                    )
                )
        elif isinstance(data, dict):
            # Can load sections or the whole json
            text = json.dumps(data, indent=2)
            documents.append(
                Document(
                    text=text,
                    metadata={
                        "source": path.name,
                        "path": str(path.resolve()),
                        "doc_type": "json"
                    }
                )
            )
        return documents
