"""A small sliding-window rate limiter (per process)."""

import threading
from collections import defaultdict, deque
from collections.abc import Callable
from time import monotonic


class RateLimiter:
    """Allows `limit` hits per `window` seconds for each key. Memory stays bounded: a key with
    no recent hits is forgotten, and at most `max_keys` keys are kept."""

    def __init__(
        self,
        limit: int,
        window: float = 60.0,
        *,
        clock: Callable[[], float] = monotonic,
        max_keys: int = 10_000,
    ) -> None:
        self._limit = limit
        self._window = window
        self._clock = clock
        self._max_keys = max_keys
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self._clock()
        with self._lock:
            if key not in self._hits and len(self._hits) >= self._max_keys:
                self._forget_idle(now)
                if len(self._hits) >= self._max_keys:
                    return False  # too many different callers at once: refuse new ones
            hits = self._hits[key]
            while hits and hits[0] <= now - self._window:
                hits.popleft()
            if len(hits) >= self._limit:
                return False
            hits.append(now)
            return True

    def _forget_idle(self, now: float) -> None:
        for key in [k for k, h in self._hits.items() if not h or h[-1] <= now - self._window]:
            del self._hits[key]
