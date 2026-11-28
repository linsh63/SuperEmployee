"""Request timing, local cache and in-process rate limiting."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from time import monotonic, perf_counter

from cachetools import TTLCache


timings = ContextVar("request_timings", default=None)
request_started_at = ContextVar("request_started_at", default=None)


@contextmanager
def measure(stage):
    start = perf_counter()
    try:
        yield
    finally:
        record = timings.get()
        if record is not None:
            record[stage] = record.get(stage, 0.0) + (perf_counter() - start) * 1_000


class CacheStore:
    def __init__(self):
        self._values = TTLCache(maxsize=1_024, ttl=60)
        self._counters = TTLCache(maxsize=10_000, ttl=120)
        self._lock = RLock()

    def get(self, key):
        with self._lock:
            return self._values.get(key)

    def put(self, key, value):
        with self._lock:
            self._values[key] = value

    def invalidate(self):
        with self._lock:
            self._values.clear()

    def allow(self, key, limit):
        window_key = (key, int(monotonic() // 60))
        with self._lock:
            count = self._counters.get(window_key, 0)
            if count >= limit:
                return False
            self._counters[window_key] = count + 1
            return True
