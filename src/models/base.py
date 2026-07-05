"""Abstract base classes for LLM clients."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelResponse:
    content: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int       # 0 for non-reasoning models
    latency_s: float
    model_id: str
    finish_reason: str         # "stop", "length", "error"
    raw: dict = field(default_factory=dict)  # Full API response for debugging


class LLMClient(ABC):
    """Unified interface for all LLM providers."""

    model_id: str
    cost_per_1k_input: float
    cost_per_1k_output: float
    supports_thinking: bool

    @abstractmethod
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
        """Send a chat completion request and return a ModelResponse.

        Args:
            stop: Optional list of stop sequences. Generation halts when any is emitted.
            response_format: Optional structured-output spec. Currently honoured by
                OllamaClient (passed as the native `format` field — either the string
                "json" or a JSON-schema dict). Other clients accept and ignore it.
        """
        ...

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Estimate USD cost for a given token count."""
        return (
            input_tokens / 1000 * self.cost_per_1k_input
            + output_tokens / 1000 * self.cost_per_1k_output
        )
