"""Google Gemini client via the v1beta REST API (no SDK dependency).

Targets gemini-3.1-pro-preview (a thinking model). Uses httpx directly against
generativelanguage.googleapis.com so no google-generativeai install is needed;
the API key is sent in the x-goog-api-key header.

Empirical notes (verified against gemini-3.1-pro-preview, 2026-07):

  1. THINKING cannot be fully disabled on the Gemini 3.x Pro family. With no
     thinkingConfig at all the model still thinks at its default level ("high",
     dynamic budget). When thinking=False we therefore just OMIT thinkingConfig —
     the model still spends thought tokens, we simply don't constrain them.
     When thinking=True we send generationConfig.thinkingConfig =
     {"thinkingBudget": <budget>, "includeThoughts": false}. Both the legacy
     `thinkingBudget` (int) and the Gemini-3 `thinkingLevel` ("low"/"high")
     forms are accepted by 3.1-pro-preview; we use thinkingBudget because it
     gives finer cost control.

  2. Thought tokens COUNT AGAINST maxOutputTokens (verified: maxOutputTokens=25
     returns finishReason=MAX_TOKENS with thoughtsTokenCount=20). Because the
     model always thinks (see 1), we enlarge maxOutputTokens by the thinking
     budget whenever the model is thinking-capable — mirroring VLLMClient —
     so the final answer isn't truncated by its own reasoning.

  3. STRUCTURED OUTPUT coexists with thinking. A JSON-schema dict is translated
     to Gemini's OpenAPI-ish responseSchema dialect (type/properties/required/
     enum/items kept, types uppercased, unsupported keywords stripped) and sent
     with responseMimeType="application/json". The string "json" enables loose
     JSON mode (responseMimeType only). None means plain text.

  4. usageMetadata.candidatesTokenCount EXCLUDES thoughts; thoughtsTokenCount
     reports them separately. We map candidatesTokenCount -> output_tokens and
     thoughtsTokenCount -> thinking_tokens. NOTE: Google bills thought tokens
     at the OUTPUT rate, so estimate_cost(input, output) — which run.py calls
     with output_tokens only — UNDERSTATES true spend; add thinking_tokens at
     the output rate for real cost accounting.

  5. On MAX_TOKENS (or safety blocks) candidates[0].content.parts may be
     missing entirely -> content "". finishReason STOP -> "stop",
     MAX_TOKENS -> "length", anything else is passed through lowercased.

Pricing defaults (Gemini API pricing page, July 2026, prompts <= 200k tokens):
gemini-3.1-pro-preview $2.00 / 1M input, $12.00 / 1M output (thoughts billed
as output) => 0.002 / 0.012 per 1k.
"""
from __future__ import annotations

import re
import os
import time
from typing import Optional

from .base import LLMClient, ModelResponse

_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

# Schema keywords Gemini's responseSchema (OpenAPI-subset) understands. Anything
# else (additionalProperties, $schema, title, pattern, ...) is stripped.
_PASSTHROUGH_KEYS = (
    "required", "enum", "description", "nullable", "format",
    "minItems", "maxItems", "minimum", "maximum",
)


def _to_gemini_schema(schema: dict) -> dict:
    """Translate a JSON-schema dict into Gemini's OpenAPI-ish responseSchema."""
    out: dict = {}
    for key, val in schema.items():
        if key == "type" and isinstance(val, str):
            out["type"] = val.upper()
        elif key == "properties" and isinstance(val, dict):
            out["properties"] = {
                name: _to_gemini_schema(sub) if isinstance(sub, dict) else sub
                for name, sub in val.items()
            }
            # Keeps emitted field order matching the schema (supported knob).
            out["propertyOrdering"] = list(val.keys())
        elif key == "items" and isinstance(val, dict):
            out["items"] = _to_gemini_schema(val)
        elif key in _PASSTHROUGH_KEYS:
            out[key] = val
        # anything else: unsupported by Gemini's dialect — strip it
    return out


class GoogleClient(LLMClient):
    """Client for Google Gemini models via the v1beta generateContent REST API."""

    def __init__(
        self,
        model_id: str = "gemini-3.1-pro-preview",
        api_key: Optional[str] = None,
        supports_thinking: bool = False,
        thinking_budget: int = 8000,
        timeout: int = 900,
        cost_per_1k_input: float = 0.002,
        cost_per_1k_output: float = 0.012,
        api_base: str = _API_BASE,
    ):
        self.model_id = model_id
        self.supports_thinking = supports_thinking
        self.cost_per_1k_input = cost_per_1k_input
        self.cost_per_1k_output = cost_per_1k_output
        self._thinking_budget = thinking_budget
        self._timeout = timeout
        self._api_base = api_base.rstrip("/")

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise EnvironmentError(
                "Gemini API key missing: pass api_key or set GEMINI_API_KEY"
            )

        try:
            import httpx
        except ImportError as e:
            raise ImportError("httpx package required: pip install httpx") from e

        self._httpx = httpx
        # httpx.Client is thread-safe; run.py may call complete() concurrently.
        self._http = httpx.Client(
            timeout=timeout,
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        )

    # ------------------------------------------------------------------
    # Request building
    # ------------------------------------------------------------------

    @staticmethod
    def _to_contents(messages: list[dict]) -> tuple[Optional[dict], list[dict]]:
        """Convert OpenAI-style messages to (systemInstruction, contents).

        Gemini uses roles "user"/"model"; system prompts go in a separate
        systemInstruction field.
        """
        system_parts: list[str] = []
        contents: list[dict] = []
        for msg in messages:
            role, text = msg["role"], msg["content"]
            if role == "system":
                system_parts.append(text)
            else:
                contents.append({
                    "role": "model" if role == "assistant" else "user",
                    "parts": [{"text": text}],
                })
        system_instruction = (
            {"parts": [{"text": "\n\n".join(system_parts)}]} if system_parts else None
        )
        return system_instruction, contents

    def _generation_config(
        self,
        temperature: float,
        max_tokens: int,
        use_thinking: bool,
        budget: int,
        stop: Optional[list[str]],
        response_format: Optional[dict | str],
    ) -> dict:
        # Gemini 3.x Pro ALWAYS thinks and thought tokens count against
        # maxOutputTokens (verified empirically) — enlarge for any
        # thinking-capable model or the answer gets truncated by its own
        # reasoning, surfacing as finishReason=MAX_TOKENS with empty parts.
        effective_max = max_tokens + budget if self.supports_thinking else max_tokens

        cfg: dict = {
            "temperature": temperature,
            "maxOutputTokens": effective_max,
        }
        if stop:
            cfg["stopSequences"] = stop

        if use_thinking:
            cfg["thinkingConfig"] = {
                "thinkingBudget": budget,
                "includeThoughts": False,
            }
        # else: omit thinkingConfig — Gemini 3.x Pro cannot disable thinking;
        # the model falls back to its default dynamic ("high") thinking level.

        if isinstance(response_format, dict):
            cfg["responseMimeType"] = "application/json"
            cfg["responseSchema"] = _to_gemini_schema(response_format)
        elif response_format == "json":
            cfg["responseMimeType"] = "application/json"
        return cfg

    # ------------------------------------------------------------------
    # HTTP with single 429 retry
    # ------------------------------------------------------------------

    @staticmethod
    def _retry_delay_s(error_body: dict, default: float = 20.0) -> float:
        """Extract RetryInfo.retryDelay (e.g. '17s') from a 429 error body."""
        try:
            for detail in error_body.get("error", {}).get("details", []):
                if str(detail.get("@type", "")).endswith("RetryInfo"):
                    m = re.match(r"([0-9.]+)s?", str(detail.get("retryDelay", "")))
                    if m:
                        return min(float(m.group(1)) + 1.0, 65.0)
        except Exception:
            pass
        return default

    def _post(self, url: str, body: dict):
        """POST with exactly one retry-with-backoff on 429."""
        resp = self._http.post(url, json=body)
        if resp.status_code == 429:
            try:
                delay = self._retry_delay_s(resp.json())
            except Exception:
                delay = 20.0
            time.sleep(delay)
            resp = self._http.post(url, json=body)
        return resp

    # ------------------------------------------------------------------
    # Completion
    # ------------------------------------------------------------------

    def complete(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        thinking: bool = False,
        thinking_budget: Optional[int] = None,
        stop: Optional[list[str]] = None,
        response_format: Optional[dict | str] = None,
    ) -> ModelResponse:
        start = time.time()
        use_thinking = bool(thinking and self.supports_thinking)
        budget = thinking_budget if thinking_budget is not None else self._thinking_budget

        system_instruction, contents = self._to_contents(messages)
        body: dict = {
            "contents": contents,
            "generationConfig": self._generation_config(
                temperature, max_tokens, use_thinking, budget, stop, response_format
            ),
        }
        if system_instruction:
            body["systemInstruction"] = system_instruction

        url = f"{self._api_base}/models/{self.model_id}:generateContent"

        try:
            resp = self._post(url, body)
            latency = time.time() - start

            if resp.status_code != 200:
                try:
                    detail = resp.json().get("error", {}).get("message", resp.text[:500])
                except Exception:
                    detail = resp.text[:500]
                return ModelResponse(
                    content="",
                    input_tokens=0,
                    output_tokens=0,
                    thinking_tokens=0,
                    latency_s=latency,
                    model_id=self.model_id,
                    finish_reason="error",
                    raw={
                        "error": f"{resp.status_code}: {detail}",
                        "type": "HTTPStatusError",
                        "status": resp.status_code,
                    },
                )

            data = resp.json()
            candidates = data.get("candidates") or []
            if candidates:
                cand = candidates[0]
                # parts can be missing entirely on MAX_TOKENS / safety stops.
                parts = (cand.get("content") or {}).get("parts") or []
                content = "".join(
                    p.get("text", "") for p in parts if not p.get("thought")
                )
                fr = str(cand.get("finishReason") or "STOP")
                finish_reason = {"STOP": "stop", "MAX_TOKENS": "length"}.get(
                    fr, fr.lower()
                )
            else:
                # Prompt blocked (safety / recitation) — no candidates at all.
                content = ""
                block = (data.get("promptFeedback") or {}).get("blockReason", "blocked")
                finish_reason = str(block).lower()

            usage = data.get("usageMetadata") or {}
            return ModelResponse(
                content=content,
                input_tokens=int(usage.get("promptTokenCount", 0)),
                # candidatesTokenCount excludes thoughts (billed separately at
                # the output rate — see module docstring note 4).
                output_tokens=int(usage.get("candidatesTokenCount", 0)),
                thinking_tokens=int(usage.get("thoughtsTokenCount", 0)),
                latency_s=latency,
                model_id=self.model_id,
                finish_reason=finish_reason,
                raw={
                    "usageMetadata": usage,
                    "finishReason": finish_reason,
                    "modelVersion": data.get("modelVersion", ""),
                },
            )
        except Exception as e:
            latency = time.time() - start
            detail = str(e)
            if isinstance(e, self._httpx.HTTPStatusError):
                detail = f"{e.response.status_code}: {e.response.text[:500]}"
            return ModelResponse(
                content="",
                input_tokens=0,
                output_tokens=0,
                thinking_tokens=0,
                latency_s=latency,
                model_id=self.model_id,
                finish_reason="error",
                raw={"error": detail, "type": type(e).__name__},
            )
