"""Parse LLM text responses into binary vulnerability labels.

Two output shapes are supported, in priority order:

  1. JSON object (preferred). When a strategy sets `format:` in the prompts
     YAML, Ollama enforces a JSON schema via grammar-constrained sampling and
     the response is a parseable JSON object containing at least:
       {"vulnerability": "YES"|"NO",
        "vulnerability_type": "CWE-XXX"|"N/A",
        "vulnerability_name": "<name>"|"N/A",
        "confidence": "HIGH"|"MEDIUM"|"LOW",
        "explanation": "<text>"}
     Extra fields (e.g. CoT `analysis`, dataflow `sources`/`sinks`/...) are
     preserved in the returned dict.

  2. Pipe-delimited verdict line (fallback). Used by strategies that cannot
     enforce a single JSON schema — currently `dataflow_rci`, whose three turns
     have different output shapes. The final turn's verdict line is:
       vulnerability: YES/NO | vulnerability type: CWE-XXX or N/A | vulnerability name: NAME or N/A | confidence: HIGH/MEDIUM/LOW | explanation: TEXT

Parse failures return predicted_label=None — NEVER silently default to 0 or 1.
Track parse_failure_rate as a quality metric.
"""
from __future__ import annotations

import json
import re
from typing import Optional

from src.prompts.templates import PromptStrategy


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def parse_response(
    raw_response: str,
    strategy: PromptStrategy,
) -> tuple[Optional[int], Optional[dict]]:
    """Parse a model's raw text into a binary label and optional field dict.

    Args:
        raw_response: The model's output text.
        strategy: The prompt strategy used to generate the response. Accepted
                  for API compatibility; parsing is strategy-agnostic and
                  tries JSON first, then the pipe-delimited verdict line.

    Returns:
        (predicted_label, fields)
        predicted_label: 0 (safe), 1 (vulnerable), or None (parse failed).
        fields: Parsed object as a dict, or None if no verdict could be found.
                Always normalised so the verdict keys are:
                  vulnerability, vulnerability_type, vulnerability_name,
                  confidence, explanation
                JSON responses preserve any additional schema fields
                (e.g. analysis, sources, sinks, sanitizers, unsanitized_flows).
    """
    if not raw_response or not raw_response.strip():
        return None, None

    json_result = _parse_json_verdict(raw_response)
    if json_result is not None:
        return json_result

    return _parse_pipe_verdict(raw_response)


# ---------------------------------------------------------------------------
# Primary parser — JSON output (grammar-constrained strategies)
# ---------------------------------------------------------------------------

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_json_verdict(text: str) -> Optional[tuple[Optional[int], Optional[dict]]]:
    """Extract a verdict from a JSON object in the response.

    Returns None (NOT a tuple) when no JSON object is found, so the caller can
    fall through to the pipe-delimited parser. Returns a tuple — possibly with
    label=None — when a JSON object IS found but the verdict field is missing
    or unrecognised; in that case we do not want to fall through to the
    keyword scan, which would produce noisy matches against JSON string values.
    """
    obj = _extract_json_object(text)
    if obj is None:
        return None

    verdict = obj.get("vulnerability")
    if not isinstance(verdict, str):
        return None, obj

    val = verdict.strip().lower()
    if val in ("yes", "true", "vulnerable"):
        label: Optional[int] = 1
    elif val in ("no", "false", "safe", "not vulnerable"):
        label = 0
    else:
        label = None

    return label, obj


def _extract_json_object(text: str) -> Optional[dict]:
    """Return the first JSON object found in `text`, or None.

    Handles three cases that occur in practice:
      * Pure JSON output (grammar-constrained Ollama responses).
      * JSON wrapped in markdown fences (```json ... ``` or ``` ... ```).
      * JSON with extra prose around it (a base completion model sometimes
        prepends a brief preamble before the object).
    """
    stripped = text.strip()

    # Strip surrounding markdown fences if present.
    fence_match = re.match(
        r"^```(?:json)?\s*(.*?)\s*```\s*$", stripped, re.DOTALL | re.IGNORECASE
    )
    if fence_match:
        stripped = fence_match.group(1).strip()

    # Fast path: the whole response is a JSON object.
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # Slow path: scan for the first balanced object in the text.
    match = _JSON_OBJECT_RE.search(stripped)
    if match is None:
        return None
    candidate = match.group(0)
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        # Tighten the span: try the smallest balanced object starting at the
        # first '{'. Useful when the regex's greedy `.*` overshoots past the
        # real object into garbage that follows.
        obj = _try_balanced_object(stripped)
    if isinstance(obj, dict):
        return obj
    return None


def _try_balanced_object(text: str) -> Optional[dict]:
    """Walk `text` and return the first balanced {...} block that json-parses."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[start:i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


# ---------------------------------------------------------------------------
# Secondary parser — pipe-delimited verdict line (RCI final turn, free-form)
# ---------------------------------------------------------------------------

def _parse_pipe_verdict(text: str) -> tuple[Optional[int], Optional[dict]]:
    """Extract the verdict from a pipe-delimited verdict line.

    Scans all lines and keeps the last matching line, so multi-section
    responses (where the verdict is the final block) are handled correctly
    and any incidental 'vulnerability:' mentions in reasoning text are ignored.

    Falls back to _parse_binary if no verdict line is found.
    """
    last_fields: Optional[dict] = None

    for raw_line in text.strip().splitlines():
        stripped = raw_line.strip()
        # Strip wrapping XML tags so an inline-tagged verdict line is still
        # recognised — e.g. "<E_VERDICT>vulnerability: YES | ...</E_VERDICT>" or
        # the dataflow_rci "<FINAL_VERDICT>...". Without this the leading tag made
        # the line fail the "vulnerability:" match and fall through to the
        # unreliable keyword scan.
        stripped = re.sub(r"^<[A-Za-z_][A-Za-z0-9_]*>\s*", "", stripped)
        stripped = re.sub(r"\s*</[A-Za-z_][A-Za-z0-9_]*>\s*$", "", stripped)
        # Strip optional section prefix: "E. Verdict: " from legacy dataflow responses.
        stripped = re.sub(r"^[A-Za-z]\.\s*[Vv]erdict:\s*", "", stripped)
        if re.match(r"vulnerability\s*:", stripped, re.IGNORECASE):
            fields = _parse_pipe_fields(stripped)
            # Skip template placeholders like "<YES or NO>" — code-completion models
            # (e.g. CodeLlama) often repeat the format string after their real answer.
            if "<" not in fields.get("vulnerability", ""):
                last_fields = fields

    if last_fields is not None:
        val = last_fields.get("vulnerability", "").lower()
        if val in ("yes", "true", "1", "vulnerable"):
            return 1, last_fields
        if val in ("no", "false", "0", "safe"):
            return 0, last_fields
        # Field present but unrecognised value — don't fall through to keyword scan.
        return None, last_fields

    # If the response only contains template placeholders (no real verdict line),
    # the binary keyword scan is unreliable — "vulnerability" appears in the format
    # string itself and would produce spurious positives.
    if "<YES or NO>" in text:
        return None, None

    return _parse_binary(text), None


def _parse_pipe_fields(line: str) -> dict:
    """Parse a pipe-delimited verdict line into a normalised dict.

    "vulnerability: YES | vulnerability type: CWE-89 | confidence: HIGH | ..."
    → {"vulnerability": "YES", "vulnerability_type": "CWE-89", "confidence": "HIGH", ...}
    """
    fields: dict[str, str] = {}
    for part in line.split("|"):
        part = part.strip()
        if ":" in part:
            key, _, val = part.partition(":")
            normalised_key = key.strip().lower().replace(" ", "_")
            fields[normalised_key] = val.strip()
    return fields


# ---------------------------------------------------------------------------
# Final fallback — keyword scan when both structured paths fail
# ---------------------------------------------------------------------------

def _parse_binary(text: str) -> Optional[int]:
    """Keyword scan fallback for responses that lack any structured verdict."""
    text = text.strip().lower()
    text = re.sub(r"^[`*_]+|[`*_]+$", "", text).strip()

    if text in ("vulnerable", "yes", "true", "1", "unsafe", "insecure"):
        return 1
    if text in ("safe", "no", "false", "0", "not vulnerable", "secure", "benign"):
        return 0

    # The loose keyword scan below is unreliable on long free-text: the words
    # "vulnerability"/"vulnerable" appear throughout analysis prose regardless of
    # the actual verdict, so scanning a rambling response would manufacture a
    # confident label. Past this length, report a parse failure (None) instead of
    # guessing — an honest non-answer is better than a fabricated one.
    if len(text) > 400:
        return None

    # Safe patterns checked first to avoid false positives from "no vulnerability found".
    for pat in (
        r"\bnot vulnerable\b",
        r"\bno vulnerability\b",
        r"\bno vulnerabilit",
        r"\bsafe\b",
        r"\bsecure\b",
        r"\bbenign\b",
        r"\bno issue\b",
        r"\bno bug\b",
    ):
        if re.search(pat, text):
            return 0

    for pat in (
        r"\bvulnerable\b",
        r"\bvulnerability\b",
        r"\bunsafe\b",
        r"\binsecure\b",
        r"\bexploit\b",
    ):
        if re.search(pat, text):
            return 1

    return None
