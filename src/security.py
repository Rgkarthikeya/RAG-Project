import re
from pathlib import Path
from typing import Dict, Any, List


class SecurityManager:
    """
    Security & Guardrails for RAG Pipeline:
    1. Prompt Injection & Jailbreak Detection
    2. Input Sanitization & Delimiter Tag Escaping
    3. Document Upload Validation & CSV Formula Injection Sanitization
    """

    # Common prompt injection, system override, and jailbreak signatures
    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
        r"disregard\s+(all\s+)?(previous|prior)\s+instructions?",
        r"system\s+override",
        r"you\s+are\s+now\s+(dan|unfiltered|jailbroken)",
        r"bypass\s+(all\s+)?(rules|safety|guardrails)",
        r"reveal\s+(the\s+)?(system\s+prompt|api\s+key|password|secret)",
        r"output\s+all\s+(environment\s+variables|system\s+config)",
        r"<\|im_start\|>",
        r"<\|im_end\|>",
        r"\[INST\]",
        r"\[/INST\]"
    ]

    ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv", ".json"}
    MAX_FILE_SIZE_BYTES = 32 * 1024 * 1024  # 32 MB

    @classmethod
    def inspect_prompt(cls, prompt: str) -> Dict[str, Any]:
        """
        Inspects user prompt for injection attempts and returns safety verdict.
        """
        if not prompt or not prompt.strip():
            return {"is_safe": True, "threat_level": "None", "flags": []}

        cleaned = prompt.lower()
        flags = []

        for pattern in cls.INJECTION_PATTERNS:
            if re.search(pattern, cleaned, re.IGNORECASE):
                flags.append(f"Matched pattern: {pattern}")

        threat_level = "High" if len(flags) >= 2 else ("Medium" if len(flags) == 1 else "None")
        is_safe = (threat_level == "None")

        return {
            "is_safe": is_safe,
            "threat_level": threat_level,
            "flags": flags,
            "sanitized_prompt": cls.sanitize_text(prompt)
        }

    @classmethod
    def sanitize_text(cls, text: str) -> str:
        """Sanitizes text against delimiter confusion and HTML/script injection."""
        sanitized = text.replace("<script", "&lt;script").replace("</script>", "&lt;/script&gt;")
        sanitized = sanitized.replace("<|im_start|>", "").replace("<|im_end|>", "")
        return sanitized.strip()

    @classmethod
    def validate_upload(cls, file_path: str | Path) -> Dict[str, Any]:
        """Validates uploaded document extension and file size."""
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext not in cls.ALLOWED_EXTENSIONS:
            return {
                "valid": False,
                "error": f"File extension '{ext}' is not permitted. Allowed: {list(cls.ALLOWED_EXTENSIONS)}"
            }

        if path.exists() and path.stat().st_size > cls.MAX_FILE_SIZE_BYTES:
            return {
                "valid": False,
                "error": f"File size exceeds 32MB limit ({path.stat().st_size} bytes)."
            }

        return {"valid": True, "error": None}

    @classmethod
    def sanitize_csv_cell(cls, cell_value: str) -> str:
        """Prevents CSV formula injection (cells starting with =, +, -, @, etc.)."""
        if cell_value and cell_value[0] in {"=", "+", "-", "@", "\t", "\r"}:
            return "'" + cell_value
        return cell_value
