from __future__ import annotations
from typing import Optional

EXTENSION_TO_LANG: dict[str, str] = {
    "c": "c",
    "h": "c",
    "cpp": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "hh": "cpp",
    "hpp": "cpp",
    "java": "java",
    "py": "python",
    "js": "javascript",
    "ts": "javascript",
    "php": "php",
    "rb": "ruby",
    "go": "go",
    "rs": "rust",
}


def detect_language(file_name: Optional[str]) -> str:
    """Infer programming language from a file name/path.

    Returns one of: "c", "cpp", "java", "python", "javascript", "php",
    "ruby", "go", "rust", "unknown".
    """
    if not file_name or file_name.lower() in ("none", "null", ""):
        return "unknown"
    # Take the last component, then the extension after the last dot
    base = file_name.rsplit("/", 1)[-1]
    if "." not in base:
        return "unknown"
    ext = base.rsplit(".", 1)[-1].lower()
    return EXTENSION_TO_LANG.get(ext, "unknown")
