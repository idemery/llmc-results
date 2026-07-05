"""Ollama native /api/chat client with strict JSON schema (`format`) support.

Unlike OpenAICompatClient (which targets Ollama's /v1/chat/completions OpenAI
shim), this client speaks Ollama's native API directly so the `format` field
can carry a full JSON schema dict — Ollama then constrains the model's output
to match that schema, producing strict structured JSON.

The schema is supplied per-call via `complete(..., response_format=...)`.
Pass either:
  - the string "json"   → loose JSON mode (no schema)
  - a dict (JSON schema) → strict structured output
  - None                 → no format constraint (free-form text)
"""
from __future__ import annotations

import json
import os
import time
from typing import Optional

from .base import LLMClient, ModelResponse


class OllamaClient(LLMClient):
    """Client for Ollama's native /api/chat endpoint.

    Use this client (rather than OpenAICompatClient) when you need strict
    JSON schema-constrained output via the `format` field.
    """

    def __init__(
        self,
        model_id: str,
        base_url: str = "http://localhost:11434",
        api_key: Optional[str] = None,
        api_key_env: Optional[str] = None,
        cost_per_1k_input: float = 0.0,
        cost_per_1k_output: float = 0.0,
        supports_thinking: bool = False,
        timeout: int = 900,   # was 120; CPU-bound local models + thinking+cot/RCI calls
                              # (num_predict up to ~10k tokens) can run several minutes
        keep_alive: Optional[str] = None,
    ):
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.cost_per_1k_input = cost_per_1k_input
        self.cost_per_1k_output = cost_per_1k_output
        self.supports_thinking = supports_thinking
        self._timeout = timeout
        self._keep_alive = keep_alive

        if api_key:
            self._api_key = api_key
        elif api_key_env:
            self._api_key = os.environ.get(api_key_env)
        else:
            self._api_key = None

        try:
            import httpx
            headers = {"Content-Type": "application/json"}
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
            self._http = httpx.Client(
                base_url=self.base_url,
                timeout=timeout,
                verify=False,
                headers=headers,
            )
        except ImportError as e:
            raise ImportError("httpx package required: pip install httpx") from e

    def complete(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        thinking: bool = False,
        thinking_budget: int = 8000,
        stop: Optional[list[str]] = None,
        response_format: Optional[dict | str] = None,
    ) -> ModelResponse:
        use_thinking = bool(thinking and self.supports_thinking)

        options: dict = {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        if stop:
            options["stop"] = stop

        # Reasoning models (qwen3.6, gpt-oss, ...) need special handling. Empirically
        # on current Ollama builds:
        #   - think=true + strict `format` (JSON-schema grammar) returns EMPTY content
        #     (the grammar conflicts with the reasoning channel).
        #   - think=true WITHOUT format works: the model reasons into the `thinking`
        #     field and emits the answer in `content` — given enough token budget.
        # So when reasoning is ON we DROP the schema (the prompt already asks for the
        # pipe-delimited verdict, which the text parser handles) and enlarge
        # num_predict so reasoning tokens don't crowd out the verdict.
        if use_thinking:
            response_format = None
            options["num_predict"] = max_tokens + thinking_budget

        payload: dict = {
            "model": self.model_id,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if response_format is not None:
            payload["format"] = response_format
        # Set `think` EXPLICITLY for reasoning-capable models. Without it they default
        # to thinking-ON and (with a small budget) burn it all on hidden reasoning,
        # returning empty content. Normal instruct models (supports_thinking False)
        # omit the key entirely to preserve prior behaviour.
        if self.supports_thinking:
            payload["think"] = use_thinking
        if self._keep_alive is not None:
            payload["keep_alive"] = self._keep_alive

        start = time.time()
        try:
            resp = self._http.post("/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            latency = time.time() - start

            msg = data.get("message") or {}
            content = msg.get("content") or ""
            finish_reason = data.get("done_reason") or ("stop" if data.get("done") else "length")

            input_tokens = int(data.get("prompt_eval_count", 0) or 0)
            output_tokens = int(data.get("eval_count", 0) or 0)

            # Native API does not separately count thinking tokens; if the model
            # emitted a `thinking` field, surface it but leave the count at 0.
            thinking_text = msg.get("thinking") or ""
            raw = {
                "model": data.get("model"),
                "created_at": data.get("created_at"),
                "done_reason": data.get("done_reason"),
                "total_duration": data.get("total_duration"),
                "load_duration": data.get("load_duration"),
                "prompt_eval_duration": data.get("prompt_eval_duration"),
                "eval_duration": data.get("eval_duration"),
            }
            if thinking_text:
                raw["thinking"] = thinking_text

            return ModelResponse(
                content=content,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                thinking_tokens=0,
                latency_s=latency,
                model_id=self.model_id,
                finish_reason=finish_reason,
                raw=raw,
            )
        except Exception as e:
            latency = time.time() - start
            detail = str(e)
            try:
                import httpx
                if isinstance(e, httpx.HTTPStatusError):
                    detail = f"{e.response.status_code}: {e.response.text[:500]}"
            except Exception:
                pass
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
