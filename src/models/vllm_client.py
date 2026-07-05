"""vLLM OpenAI-compatible client with JSON-schema structured output and reasoning.

vLLM serves an OpenAI-compatible /v1/chat/completions API, so this reuses the
`openai` SDK transport (like OpenAICompatClient) but, unlike that client, it:

  1. ACTUALLY forwards a structured-output spec. vLLM enforces a JSON schema via
     the OpenAI-standard `response_format={"type": "json_schema", ...}` (the old
     `guided_json` field was removed in vLLM v0.12). OpenAICompatClient silently
     drops `response_format`; this client translates and sends it.

  2. Handles reasoning ("thinking") models. When the server is launched with
     `--reasoning-parser <name>`, vLLM returns the chain-of-thought in a SEPARATE
     `message.reasoning` field and keeps the final answer in `message.content`, so
     schema-constrained output and reasoning COEXIST (the schema binds only the
     final content). Thinking is toggled per request via
     `extra_body={"chat_template_kwargs": {<thinking_kwarg>: <value>}}`.

     IMPORTANT: this only works if the server was started with `--reasoning-parser`.
     Without it the reasoning text leaks into `content` and the downstream parser's
     keyword fallback rejects long prose (parse failure).

Reasoning tokens are billed against `max_tokens`, so when thinking is on we enlarge
the budget by `thinking_budget` (mirrors OllamaClient) to avoid truncating the verdict.
"""
from __future__ import annotations

import os
import time
from typing import Optional

from .base import LLMClient, ModelResponse


class VLLMClient(LLMClient):
    """Client for a vLLM OpenAI-compatible server (local or remote, e.g. vast.ai)."""

    def __init__(
        self,
        model_id: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: Optional[str] = None,
        api_key_env: Optional[str] = None,
        cost_per_1k_input: float = 0.0,
        cost_per_1k_output: float = 0.0,
        supports_thinking: bool = False,
        timeout: int = 900,
        thinking_kwarg: str = "enable_thinking",
        thinking_values: Optional[dict] = None,
        thinking_budget: int = 8000,
    ):
        self.model_id = model_id
        self.base_url = base_url
        self.cost_per_1k_input = cost_per_1k_input
        self.cost_per_1k_output = cost_per_1k_output
        self.supports_thinking = supports_thinking
        self._timeout = timeout
        # Extra output budget granted when thinking is on (reasoning tokens count
        # against max_tokens). Heavy reasoners (GLM-5.2, MiniMax, DeepSeek) need
        # a larger budget or they truncate before emitting the final verdict.
        self._thinking_budget = thinking_budget
        # Key inside chat_template_kwargs that toggles reasoning (family-specific:
        # "enable_thinking" for Qwen/GLM, "thinking" for DeepSeek/MiniMax/Granite).
        self._thinking_kwarg = thinking_kwarg
        # Optional map bool -> family-specific value (e.g. MiniMax wants the strings
        # "enabled"/"disabled" rather than a bare boolean). None => pass the bool.
        self._thinking_values = thinking_values

        # Resolve API key: explicit > env var > "EMPTY" (vLLM's convention for a
        # server started without --api-key).
        if api_key:
            self._api_key = api_key
        elif api_key_env:
            self._api_key = os.environ.get(api_key_env, "EMPTY")
        else:
            self._api_key = "EMPTY"

        try:
            import httpx
            from openai import OpenAI
            self._client = OpenAI(
                base_url=base_url,
                api_key=self._api_key,
                timeout=timeout,
                http_client=httpx.Client(
                    verify=False,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                ),
            )
        except ImportError as e:
            raise ImportError("openai package required: pip install openai") from e

    @staticmethod
    def _to_response_format(response_format: Optional[dict | str]) -> Optional[dict]:
        """Translate our internal format spec into vLLM's OpenAI-compatible field."""
        if response_format is None:
            return None
        if isinstance(response_format, str):
            # "json" => loose JSON object mode.
            return {"type": "json_object"} if response_format == "json" else None
        # A JSON-schema dict => strict schema-guided decoding.
        return {
            "type": "json_schema",
            "json_schema": {"name": "verdict", "schema": response_format},
        }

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

        # Reasoning tokens count against max_tokens; enlarge so the verdict survives.
        budget = thinking_budget if thinking_budget is not None else self._thinking_budget
        effective_max = max_tokens + budget if use_thinking else max_tokens

        kwargs: dict = {
            "model": self.model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": effective_max,
        }
        if stop:
            kwargs["stop"] = stop

        # Forward the JSON schema. Keep it ON even when thinking is on — vLLM binds
        # the schema only to the final content, reasoning goes to a separate channel.
        fmt = self._to_response_format(response_format)
        if fmt is not None:
            kwargs["response_format"] = fmt

        # Toggle reasoning per request, only for reasoning-capable models (plain
        # instruct chat templates may reject the kwarg).
        extra_body: dict = {}
        if self.supports_thinking:
            val = (
                self._thinking_values.get(use_thinking, use_thinking)
                if self._thinking_values
                else use_thinking
            )
            extra_body["chat_template_kwargs"] = {self._thinking_kwarg: val}

        try:
            resp = self._client.chat.completions.create(
                **kwargs, extra_body=extra_body or None
            )
            latency = time.time() - start

            choice = resp.choices[0]
            msg = choice.message
            content = msg.content or ""
            finish_reason = choice.finish_reason or "stop"

            # Reasoning text lives in a separate field (name varies across vLLM
            # versions: `reasoning` is current, `reasoning_content` is the old name).
            reasoning = getattr(msg, "reasoning", None) or getattr(
                msg, "reasoning_content", None
            ) or ""

            usage = resp.usage
            input_tokens = usage.prompt_tokens if usage else 0
            # completion_tokens already includes reasoning tokens — do not add.
            output_tokens = usage.completion_tokens if usage else 0
            thinking_tokens = 0
            details = getattr(usage, "completion_tokens_details", None) if usage else None
            if details is not None:
                thinking_tokens = int(getattr(details, "reasoning_tokens", 0) or 0)
            # Some vLLM builds (e.g. 0.24 V2 runner) don't populate
            # completion_tokens_details.reasoning_tokens even when a
            # --reasoning-parser separated the reasoning into `message.reasoning`.
            # Fall back to a ~chars/4 estimate so the thinking metric isn't lost.
            if thinking_tokens == 0 and reasoning:
                thinking_tokens = len(reasoning) // 4

            raw = resp.model_dump() if hasattr(resp, "model_dump") else {}
            if reasoning and "reasoning" not in raw:
                raw["reasoning"] = reasoning

            return ModelResponse(
                content=content,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                thinking_tokens=thinking_tokens,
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
