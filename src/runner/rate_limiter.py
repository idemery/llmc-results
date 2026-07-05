"""Simple per-provider rate limiter."""
from __future__ import annotations

import time
from collections import deque


class RateLimiter:
    """Sliding-window rate limiter (requests per minute per provider)."""

    # Conservative defaults — adjust based on your API tier
    LIMITS: dict[str, int] = {
        "anthropic": 50,
        # Gemini Tier-1 enforces a $10-per-10-minute SPEND cap; RCI turns with
        # thinking can hit ~$0.06/call, so 12 req/min keeps worst case ~$7/10min.
        "google": 12,
        "ollama": 999,
        "openai": 200,
    }

    def __init__(self, overrides: Optional[dict[str, int]] = None):
        limits = dict(self.LIMITS)
        if overrides:
            limits.update(overrides)
        self._limits = limits
        # Track timestamps of last N requests per provider
        self._windows: dict[str, deque] = {k: deque() for k in limits}

    def wait_if_needed(self, provider: str) -> None:
        """Sleep if the per-minute rate limit would be exceeded."""
        limit = self._limits.get(provider, 60)
        if limit >= 999:
            return  # Local models — no rate limiting needed

        window = self._windows.setdefault(provider, deque())
        now = time.monotonic()

        # Drop timestamps older than 60 seconds
        while window and now - window[0] > 60.0:
            window.popleft()

        if len(window) >= limit:
            # Must wait until the oldest request is > 60 s old
            wait_s = 60.0 - (now - window[0]) + 0.1
            if wait_s > 0:
                time.sleep(wait_s)
            # Re-purge after sleeping
            now = time.monotonic()
            while window and now - window[0] > 60.0:
                window.popleft()

        window.append(time.monotonic())


# Optional[dict] needs to be importable
from typing import Optional  # noqa: E402
