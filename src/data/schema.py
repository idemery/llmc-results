from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Sample:
    """Minimal normalized sample written by dataset normalizers and read by run.py."""
    id: str           # "{dataset}_{idx}"
    code: str         # raw function source code
    label: int        # 0=safe, 1=vulnerable
    language: str     # "c", "python", "java", etc.
    cwe_id: str       # primary CWE (e.g. "CWE-787") or "" if unknown


@dataclass
class CodeSample:
    sample_id: str           # "{dataset}_{original_idx}"
    func: str                # Raw function source code
    label: int               # 0=clean, 1=vulnerable (ground truth)
    language: str            # "c", "cpp", "python", "java", "javascript", "php", "unknown"
    cwe_ids: list[str]       # e.g. ["CWE-787"] or []
    cve_id: Optional[str]    # e.g. "CVE-2021-1234" or None
    dataset: str             # "primevul", "megavul", "devign", etc.
    project: Optional[str]   # Source project name
    metadata: dict = field(default_factory=dict)  # Any extra fields


@dataclass
class PredictionRecord:
    sample_id: str
    model: str
    dataset: str
    prompt_strategy: str
    temperature: float
    repetition: int
    predicted_label: Optional[int]   # 0 or 1; None if parse failed
    raw_response: str
    parsed_json: Optional[dict]      # Populated for structured_output strategy
    input_tokens: int
    output_tokens: int
    thinking_tokens: int             # 0 for non-reasoning models
    latency_s: float
    cost_usd: float
    error: Optional[str]             # Non-None if the API call itself failed
    timestamp: str                   # ISO 8601
    metadata: dict = field(default_factory=dict)  # e.g. {"thinking_override": True}
    language: str = ""               # "c", "python", "java", etc.; "" if unknown
