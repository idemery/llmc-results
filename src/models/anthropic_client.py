"""Anthropic Claude client with extended thinking support."""
from __future__ import annotations

import os
import time
from typing import Optional

from .base import LLMClient, ModelResponse


class AnthropicClient(LLMClient):
    """Client for Anthropic Claude models.

    Supports extended thinking mode. Note: when thinking=True, temperature
    is forced to 1.0 as required by the Anthropic API.
    """

    def __init__(
        self,
        model_id: str = "claude-opus-4-6",
        cost_per_1k_input: float = 0.015,
        cost_per_1k_output: float = 0.075,
        timeout: int = 120,
        thinking_budget: int = 8000,
    ):
        self.model_id = model_id
        self.cost_per_1k_input = cost_per_1k_input
        self.cost_per_1k_output = cost_per_1k_output
        self.supports_thinking = True
        self._timeout = timeout
        self._thinking_budget = thinking_budget
        # Claude 5-era API replaces thinking.type="enabled"+budget_tokens with
        # type="adaptive" + output_config.effort; current models all accept it
        # (enabled+budget is deprecated), so adaptive is the default. If an older
        # deployment rejects it, the 400-retry below flips this off and retries.
        self._adaptive_thinking: Optional[bool] = True

        api_key = os.environ.get("CLAUDE_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "CLAUDE_API_KEY (or ANTHROPIC_API_KEY) environment variable not set"
            )

        try:
            import httpx
            import anthropic
            self._client = anthropic.Anthropic(
                api_key=api_key,
                timeout=timeout,
                http_client=httpx.Client(verify=False),
            )
        except ImportError as e:
            raise ImportError("anthropic package required: pip install anthropic") from e

    def complete(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        thinking: bool = False,
        thinking_budget: int = 5000,
        stop: Optional[list[str]] = None,
        response_format: Optional[dict | str] = None,
    ) -> ModelResponse:
        import anthropic

        # Separate system message if present
        system: Optional[str] = None
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system = msg["content"]
            else:
                chat_messages.append(msg)

        kwargs: dict = {
            "model": self.model_id,
            "messages": chat_messages,
            "max_tokens": max_tokens,
        }
        if system:
            kwargs["system"] = system
        if stop:
            kwargs["stop_sequences"] = stop

        thinking_tokens = 0
        metadata: dict = {}

        if thinking:
            # Anthropic requires temperature=1.0 when thinking is enabled, and
            # max_tokens must exceed the thinking spend — enlarge like the other
            # reasoning clients so the verdict survives.
            kwargs["temperature"] = 1.0
            kwargs["max_tokens"] = max_tokens + thinking_budget
            if self._adaptive_thinking:
                kwargs["thinking"] = {"type": "adaptive"}
                kwargs["output_config"] = {"effort": "high"}
            else:
                kwargs["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": thinking_budget,
                }
            metadata["thinking_temperature_override"] = True
        else:
            kwargs["temperature"] = temperature

        start = time.time()
        try:
            try:
                resp = self._client.messages.create(**kwargs)
            except anthropic.BadRequestError as e:
                # Dialect mismatch — flip between adaptive and enabled+budget,
                # remember the working one, and retry once.
                msg = str(e)
                if thinking and not self._adaptive_thinking and "adaptive" in msg:
                    self._adaptive_thinking = True
                    kwargs["thinking"] = {"type": "adaptive"}
                    kwargs["output_config"] = {"effort": "high"}
                    resp = self._client.messages.create(**kwargs)
                elif thinking and self._adaptive_thinking and (
                    "adaptive" in msg or "output_config" in msg
                ):
                    self._adaptive_thinking = False
                    kwargs.pop("output_config", None)
                    kwargs["thinking"] = {
                        "type": "enabled",
                        "budget_tokens": thinking_budget,
                    }
                    resp = self._client.messages.create(**kwargs)
                else:
                    raise
            latency = time.time() - start

            # Extract text content (skip thinking blocks). The API does not
            # report per-block thinking token counts — estimate ~chars/4 from
            # the thinking text (same fallback as VLLMClient).
            content_parts = []
            for block in resp.content:
                if hasattr(block, "type") and block.type == "thinking":
                    thinking_tokens += len(getattr(block, "thinking", "") or "") // 4
                elif hasattr(block, "text"):
                    content_parts.append(block.text)
            content = "\n".join(content_parts)

            input_tokens = resp.usage.input_tokens
            output_tokens = resp.usage.output_tokens

            return ModelResponse(
                content=content,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                thinking_tokens=thinking_tokens,
                latency_s=latency,
                model_id=self.model_id,
                finish_reason=resp.stop_reason or "stop",
                raw={"id": resp.id, "usage": {"input": input_tokens, "output": output_tokens}},
            )
        except anthropic.APIError as e:
            latency = time.time() - start
            return ModelResponse(
                content="",
                input_tokens=0,
                output_tokens=0,
                thinking_tokens=0,
                latency_s=latency,
                model_id=self.model_id,
                finish_reason="error",
                raw={"error": str(e), "type": type(e).__name__},
            )
