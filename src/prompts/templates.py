"""Prompt strategy enum and message builder."""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional, Union

import yaml

# Cache loaded prompt files keyed by resolved path.
_PROMPTS_CACHE: dict[str, dict] = {}


def _load_prompts(config_path: str) -> dict:
    """Load (and cache) the strategies dict from a prompts YAML file."""
    if not config_path:
        raise ValueError("config_path is required (no default prompts file)")
    key = str(Path(config_path).resolve())
    if key not in _PROMPTS_CACHE:
        with open(key, "r") as f:
            data = yaml.safe_load(f)
        if "strategies" not in data:
            raise ValueError(f"Prompts file {config_path!r} is missing top-level 'strategies' key")
        _PROMPTS_CACHE[key] = data["strategies"]
    return _PROMPTS_CACHE[key]


class PromptStrategy(str, Enum):
    ZERO_SHOT    = "zero_shot"     # P1 — baseline
    ROLE         = "role"          # P2 — adds persona
    COT          = "cot"           # P3 — adds step-by-step reasoning
    DATAFLOW     = "dataflow"      # P4 — adds source→sink domain structure
    DATAFLOW_RCI = "dataflow_rci"  # P5 — adds self-critique loop (multi-turn)
    FEW_SHOT     = "few_shot"      # P6 — adds labeled examples


def build_messages(
    strategy: PromptStrategy,
    code: str,
    config_path: str,
    max_code_chars: int = 6000,
) -> list[dict]:
    """Build an OpenAI-style messages list for the given strategy and code snippet.

    For FEW_SHOT, prepends example turns (user+assistant pairs) before the final query.
    For DATAFLOW_RCI, returns only the first turn; use build_rci_review_messages and
    build_rci_refine_messages to construct the subsequent turns with model responses.

    Args:
        strategy: One of the PromptStrategy enum values.
        code: Raw source code to analyse.
        config_path: Path to the per-model prompts YAML file (required).
        max_code_chars: Truncate code at this many characters to avoid context overflow.

    Returns:
        List of {"role": ..., "content": ...} dicts.
    """
    prompts = _load_prompts(config_path)
    key = strategy.value
    if key not in prompts:
        raise ValueError(f"Strategy '{key}' not defined in {config_path}")

    cfg = prompts[key]

    if len(code) > max_code_chars:
        code = code[:max_code_chars] + "\n... [truncated]"

    messages: list[dict] = []
    if cfg.get("system"):
        messages.append({"role": "system", "content": cfg["system"].strip()})

    if strategy == PromptStrategy.FEW_SHOT:
        num_examples = cfg.get("num_examples", 4)
        for ex in (cfg.get("examples") or [])[:num_examples]:
            messages.append({"role": "user", "content": ex["user"].strip()})
            messages.append({"role": "assistant", "content": ex["assistant"].strip()})

    # Plain string substitution so user_template can contain literal { and }
    # (e.g. JSON schemas shown to the model) without needing to escape them.
    user_text = cfg["user_template"].replace("{code}", code)
    messages.append({"role": "user", "content": user_text.strip()})
    return messages


def build_rci_review_messages(
    code: str,
    first_response: str,
    config_path: str,
    max_code_chars: int = 6000,
) -> list[dict]:
    """Build messages for the RCI review turn (turn 2 of 3)."""
    messages = build_messages(PromptStrategy.DATAFLOW_RCI, code, config_path, max_code_chars)
    prompts = _load_prompts(config_path)
    cfg = prompts[PromptStrategy.DATAFLOW_RCI.value]
    messages.append({"role": "assistant", "content": first_response})
    messages.append({"role": "user", "content": cfg["review_prompt"].strip()})
    return messages


def build_rci_refine_messages(
    code: str,
    first_response: str,
    review_response: str,
    config_path: str,
    max_code_chars: int = 6000,
) -> list[dict]:
    """Build messages for the RCI refine turn (turn 3 of 3)."""
    messages = build_messages(PromptStrategy.DATAFLOW_RCI, code, config_path, max_code_chars)
    prompts = _load_prompts(config_path)
    cfg = prompts[PromptStrategy.DATAFLOW_RCI.value]
    messages.append({"role": "assistant", "content": first_response})
    messages.append({"role": "user", "content": cfg["review_prompt"].strip()})
    messages.append({"role": "assistant", "content": review_response})
    messages.append({"role": "user", "content": cfg["refine_template"].strip()})
    return messages


def get_max_tokens(strategy: PromptStrategy, config_path: str) -> int:
    """Return the configured max_output_tokens for a strategy."""
    prompts = _load_prompts(config_path)
    return prompts[strategy.value].get("max_output_tokens", 256)


def get_stop_sequences(
    strategy: PromptStrategy, config_path: str
) -> Optional[list[str]]:
    """Return stop sequences for a strategy as a list, or None if not configured.

    Accepts either a string or a list in the YAML; always returns a list (or None).
    """
    prompts = _load_prompts(config_path)
    stop = prompts[strategy.value].get("stop")
    if stop is None:
        return None
    if isinstance(stop, str):
        return [stop]
    return list(stop)


def get_strategy_name(strategy: PromptStrategy, config_path: str) -> str:
    """Return the human-readable display name for a strategy."""
    prompts = _load_prompts(config_path)
    return prompts[strategy.value].get("name", strategy.value)


def get_response_format(
    strategy: PromptStrategy, config_path: str
) -> Optional[Union[dict, str]]:
    """Return the `format` value for a strategy, or None if unset.

    Used by OllamaClient to apply strict JSON schema constraints. The YAML
    value may be the string "json" or a JSON-schema dict; other shapes are
    returned as-is and the client is expected to validate.
    """
    prompts = _load_prompts(config_path)
    return prompts[strategy.value].get("format")
