"""Bounded per-client token-bucket rate limiting for inference requests."""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True)
class RateLimitDecision:
    """Result of attempting to consume one request token."""

    allowed: bool
    retry_after_seconds: float


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


class TokenBucketRateLimiter:
    """Apply a per-process token bucket while bounding client-key memory."""

    def __init__(
        self,
        requests_per_second: float,
        burst: int,
        max_clients: int,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not math.isfinite(requests_per_second) or requests_per_second <= 0:
            raise ValueError("requests_per_second must be positive and finite")
        if type(burst) is not int or burst < 1:
            raise ValueError("burst must be a positive integer")
        if type(max_clients) is not int or max_clients < 1:
            raise ValueError("max_clients must be a positive integer")

        self.requests_per_second = requests_per_second
        self.burst = burst
        self.max_clients = max_clients
        self._clock = clock
        self._buckets: OrderedDict[str, _Bucket] = OrderedDict()
        self._lock = Lock()

    @property
    def tracked_clients(self) -> int:
        with self._lock:
            return len(self._buckets)

    def check(self, client_key: str) -> RateLimitDecision:
        """Consume one token or report when the next token becomes available."""
        if not client_key:
            raise ValueError("client_key must be non-empty")

        with self._lock:
            now = self._clock()
            bucket = self._buckets.pop(client_key, None)
            if bucket is None:
                if len(self._buckets) >= self.max_clients:
                    self._buckets.popitem(last=False)
                bucket = _Bucket(tokens=float(self.burst), updated_at=now)
            else:
                elapsed = max(0.0, now - bucket.updated_at)
                bucket.tokens = min(
                    float(self.burst),
                    bucket.tokens + elapsed * self.requests_per_second,
                )
                bucket.updated_at = now

            if bucket.tokens >= 1:
                bucket.tokens -= 1
                decision = RateLimitDecision(allowed=True, retry_after_seconds=0.0)
            else:
                decision = RateLimitDecision(
                    allowed=False,
                    retry_after_seconds=(1 - bucket.tokens) / self.requests_per_second,
                )
            self._buckets[client_key] = bucket
            return decision
