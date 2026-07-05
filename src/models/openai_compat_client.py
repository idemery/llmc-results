"""OpenAI-compatible client: OpenAI API (incl. gpt-5.5 reasoning models) + generic
OpenAI-compatible endpoints (Ollama, proxies).

Differences from the plain passthrough client this replaces:

  1. FORWARDS structured output. Our internal `response_format` spec (a JSON-schema
     dict or the string "json", from the prompts YAML `format:` block) is translated
     to the OpenAI-standard field exactly like VLLMClient:
         dict schema -> {"type": "json_schema",
                         "json_schema": {"name": "verdict", "schema": <schema>,
                                         "strict": False}}
     We send strict=False first (strict=True requires additionalProperties:false and
     an all-required property list). If the API rejects the schema, the adaptive
     retry path (see 3) first re-sends a strictified schema with strict=True, then
     drops response_format entirely as a last resort — the downstream parser also
     handles pipe-delimited verdict lines.

  2. Reasoning models (gpt-5.5 & friends, `supports_thinking: true`):
       * `reasoning_effort` (e.g. "medium") is passed when thinking is enabled.
       * The token cap is sent as `max_completion_tokens` (reasoning models REJECT
         `max_tokens`) and enlarged by `thinking_budget`, because reasoning tokens
         are billed/capped inside the completion budget (mirrors VLLMClient).
       * Reasoning token count is captured from
         `usage.completion_tokens_details.reasoning_tokens` -> ModelResponse.thinking_tokens.
         Note `usage.completion_tokens` already INCLUDES reasoning tokens.

  3. Stays compatible with generic endpoints (`supports_thinking: false` => plain
     `max_tokens`, no reasoning params). A small adaptive retry loop handles 400s
     from parameter mismatches, changing ONE thing per retry (max 4):
       * `max_completion_tokens` rejected -> retry with `max_tokens` (and vice versa)
       * `temperature` rejected (reasoning models only accept the default) -> drop it
       * `reasoning_effort` rejected -> drop it
       * `response_format` schema rejected -> strictified strict=True, then drop
       * `stop` rejected -> drop it
     Applied adaptations are recorded in raw["param_adaptations"] for debugging.

  4. Error path: any final failure returns
     ModelResponse(finish_reason="error", raw={"error": ...}) like the other clients.

Pricing: base.estimate_cost() uses cost_per_1k_input/output. If not passed
explicitly, the constructor resolves them from _PRICE_TABLE by longest model-id
prefix. Prices below were read from the OpenAI pricing page
(https://developers.openai.com/api/docs/pricing) on 2026-07-04.
"""
from __future__ import annotations

import os
import time
from typing import Optional

from .base import LLMClient, ModelResponse


class OpenAICompatClient(LLMClient):
    """Client for any OpenAI-compatible /v1/chat/completions endpoint.

    Works with:
    - OpenAI API (https://api.openai.com/v1), including gpt-5.5 reasoning models
    - Local Ollama server (http://localhost:11434/v1)
    - Any other compatible proxy
    """

    # $/1K tokens (input, output). OpenAI pricing page, retrieved 2026-07-04:
    #   gpt-5.5      $5.00/M in, $30.00/M out (cached input $0.50/M — not modeled)
    #   gpt-5.5-pro  $30.00/M in, $180.00/M out
    #   gpt-5.4      $2.50/M in, $15.00/M out
    #   gpt-5.4-mini $0.75/M in, $4.50/M out
    #   gpt-5.4-nano $0.20/M in, $1.25/M out
    _PRICE_TABLE: dict[str, tuple[float, float]] = {
        "gpt-5.5-pro": (0.030, 0.180),
        "gpt-5.5": (0.005, 0.030),
        "gpt-5.4-mini": (0.00075, 0.0045),
        "gpt-5.4-nano": (0.0002, 0.00125),
        "gpt-5.4": (0.0025, 0.015),
    }

    def __init__(
        self,
        model_id: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: Optional[str] = None,
        supports_thinking: bool = False,
        reasoning_effort: Optional[str] = None,
        thinking_budget: int = 8000,
        timeout: int = 900,
        api_key_env: Optional[str] = None,
        cost_per_1k_input: Optional[float] = None,
        cost_per_1k_output: Optional[float] = None,
    ):
        self.model_id = model_id
        self.base_url = base_url
        self.supports_thinking = supports_thinking
        self._reasoning_effort = reasoning_effort
        self._thinking_budget = thinking_budget
        self._timeout = timeout

        # Learned parameter adaptations, remembered across calls so a run pays
        # the 400-and-retry cost only once (e.g. gpt-5.x rejects temperature=0).
        self._token_param = "max_completion_tokens" if supports_thinking else "max_tokens"
        self._dropped_params: set[str] = set()
        self._format_mode = "loose"  # "loose" (strict=False) | "strict" | "drop"

        # Cost: explicit kwargs win; else longest-prefix match in the price table.
        if cost_per_1k_input is None or cost_per_1k_output is None:
            table_in, table_out = 0.0, 0.0
            for prefix in sorted(self._PRICE_TABLE, key=len, reverse=True):
                if model_id.startswith(prefix):
                    table_in, table_out = self._PRICE_TABLE[prefix]
                    break
            self.cost_per_1k_input = (
                cost_per_1k_input if cost_per_1k_input is not None else table_in
            )
            self.cost_per_1k_output = (
                cost_per_1k_output if cost_per_1k_output is not None else table_out
            )
        else:
            self.cost_per_1k_input = cost_per_1k_input
            self.cost_per_1k_output = cost_per_1k_output

        # Resolve API key: explicit > env var > "ollama" fallback (keyless servers).
        if api_key:
            self._api_key = api_key
        elif api_key_env:
            self._api_key = os.environ.get(api_key_env, "ollama")
        else:
            self._api_key = "ollama"

        # Import lazily to avoid hard dependency at import time
        try:
            import httpx
            import openai
            self._openai = openai
            self._client = openai.OpenAI(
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

    # ------------------------------------------------------------------
    # Structured-output translation
    # ------------------------------------------------------------------

    @staticmethod
    def _to_response_format(response_format: Optional[dict | str]) -> Optional[dict]:
        """Translate our internal format spec into the OpenAI response_format field."""
        if response_format is None:
            return None
        if isinstance(response_format, str):
            # "json" => loose JSON object mode.
            return {"type": "json_object"} if response_format == "json" else None
        # A JSON-schema dict => schema-guided output. strict=False first: strict=True
        # demands additionalProperties:false + every property required, which our
        # prompt schemas don't guarantee. The retry path strictifies if rejected.
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "verdict",
                "schema": response_format,
                "strict": False,
            },
        }

    @classmethod
    def _strictify(cls, schema: dict) -> dict:
        """Recursively make a JSON schema strict-mode compliant.

        OpenAI strict mode requires every object to set additionalProperties:false
        and list ALL properties as required.
        """
        if not isinstance(schema, dict):
            return schema
        out = dict(schema)
        if out.get("type") == "object" or "properties" in out:
            props = {
                k: cls._strictify(v) for k, v in (out.get("properties") or {}).items()
            }
            out["properties"] = props
            out["required"] = list(props.keys())
            out["additionalProperties"] = False
        if "items" in out:
            out["items"] = cls._strictify(out["items"])
        return out

    # ------------------------------------------------------------------
    # Adaptive retry on 400 parameter rejections
    # ------------------------------------------------------------------

    def _adapt_kwargs(self, kwargs: dict, error_msg: str) -> Optional[str]:
        """Mutate kwargs to fix ONE rejected parameter; return a tag, or None.

        Each fix is also remembered on the instance so subsequent calls build
        the request correctly on the first try.
        """
        msg = error_msg.lower()

        # Token-cap parameter mismatch (both directions).
        if "max_tokens" in kwargs and (
            "max_completion_tokens" in msg or "'max_tokens'" in msg
        ):
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
            self._token_param = "max_completion_tokens"
            return "max_tokens->max_completion_tokens"
        if "max_completion_tokens" in kwargs and "max_completion_tokens" in msg:
            kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
            self._token_param = "max_tokens"
            return "max_completion_tokens->max_tokens"

        # Reasoning models only accept the default temperature.
        if "temperature" in kwargs and "temperature" in msg:
            kwargs.pop("temperature")
            self._dropped_params.add("temperature")
            return "dropped temperature"

        if "reasoning_effort" in kwargs and "reasoning" in msg:
            kwargs.pop("reasoning_effort")
            self._dropped_params.add("reasoning_effort")
            return "dropped reasoning_effort"

        if "stop" in kwargs and "stop" in msg:
            kwargs.pop("stop")
            self._dropped_params.add("stop")
            return "dropped stop"

        # Schema / response_format rejections: strictify once, then drop.
        fmt = kwargs.get("response_format")
        if fmt is not None and ("response_format" in msg or "schema" in msg or "json" in msg):
            if fmt.get("type") == "json_schema" and not fmt["json_schema"].get("strict"):
                schema = self._strictify(fmt["json_schema"]["schema"])
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "verdict",
                        "schema": schema,
                        "strict": True,
                    },
                }
                self._format_mode = "strict"
                return "response_format strict=true (strictified schema)"
            kwargs.pop("response_format")
            self._format_mode = "drop"
            return "dropped response_format"

        return None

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

        # Reasoning tokens count against the completion cap; enlarge so the
        # final verdict survives (mirrors VLLMClient / OllamaClient).
        budget = thinking_budget if thinking_budget is not None else self._thinking_budget
        effective_max = max_tokens + budget if use_thinking else max_tokens

        kwargs: dict = {
            "model": self.model_id,
            "messages": messages,
        }
        if "temperature" not in self._dropped_params:
            kwargs["temperature"] = temperature
        # Reasoning models reject max_tokens; generic endpoints may reject
        # max_completion_tokens. Start with the learned/likely-correct one,
        # the retry loop swaps if the endpoint disagrees.
        kwargs[self._token_param] = effective_max
        if (
            use_thinking
            and self._reasoning_effort
            and "reasoning_effort" not in self._dropped_params
        ):
            kwargs["reasoning_effort"] = self._reasoning_effort
        if stop and "stop" not in self._dropped_params:
            kwargs["stop"] = stop

        if self._format_mode != "drop":
            fmt = self._to_response_format(response_format)
            if fmt is not None:
                if (
                    self._format_mode == "strict"
                    and fmt.get("type") == "json_schema"
                ):
                    fmt = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "verdict",
                            "schema": self._strictify(fmt["json_schema"]["schema"]),
                            "strict": True,
                        },
                    }
                kwargs["response_format"] = fmt

        adaptations: list[str] = []
        resp = None
        last_error: Optional[Exception] = None
        for _attempt in range(5):  # first try + up to 4 single-param adaptations
            try:
                resp = self._client.chat.completions.create(**kwargs)
                break
            except Exception as e:
                last_error = e
                # Only 400 "bad parameter" errors are adaptable.
                if not isinstance(e, self._openai.BadRequestError):
                    break
                fix = self._adapt_kwargs(kwargs, str(e))
                if fix is None:
                    break
                adaptations.append(fix)

        latency = time.time() - start

        if resp is None:
            e = last_error
            detail = str(e)
            status = getattr(e, "status_code", None)
            if status is not None:
                detail = f"{status}: {detail[:800]}"
            return ModelResponse(
                content="",
                input_tokens=0,
                output_tokens=0,
                thinking_tokens=0,
                latency_s=latency,
                model_id=self.model_id,
                finish_reason="error",
                raw={
                    "error": detail,
                    "type": type(e).__name__,
                    "param_adaptations": adaptations,
                },
            )

        choice = resp.choices[0]
        content = choice.message.content or ""
        finish_reason = choice.finish_reason or "stop"

        usage = resp.usage
        input_tokens = usage.prompt_tokens if usage else 0
        # completion_tokens already includes reasoning tokens — do not add.
        output_tokens = usage.completion_tokens if usage else 0
        thinking_tokens = 0
        details = getattr(usage, "completion_tokens_details", None) if usage else None
        if details is not None:
            thinking_tokens = int(getattr(details, "reasoning_tokens", 0) or 0)

        raw = resp.model_dump() if hasattr(resp, "model_dump") else {}
        if adaptations:
            raw["param_adaptations"] = adaptations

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
