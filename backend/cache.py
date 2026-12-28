"""Thread-safe TTL + LRU cache with optional Redis backend.

Uses Redis automatically when REDIS_URL is set and reachable (requires the
`redis` package). Falls back cleanly to a bounded in-memory OrderedDict LRU
cache with per-entry TTL expiration so the API runs locally with zero extra
infrastructure.
"""

from collections import OrderedDict
import json
import logging
import os
import threading
import time
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("diagnostic_odyssey.cache")

try:
    import redis  # type: ignore
except ImportError:
    redis = None


class HybridTTLCache:
    """Bounded LRU + TTL cache backed by Redis (optional) or in-memory dict."""

    def __init__(self, max_size: int = 512, redis_url: Optional[str] = None) -> None:
        self.max_size = max_size
        self._lock = threading.Lock()
        self._store: "OrderedDict[str, Tuple[float, Any]]" = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._redis_client: Optional[Any] = None
        self.backend = "memory"

        url = redis_url if redis_url is not None else os.environ.get("REDIS_URL")
        if url and redis is not None:
            try:
                client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=1.5)
                client.ping()
                self._redis_client = client
                self.backend = "redis"
                logger.info("Cache initialized with Redis backend.")
            except Exception as exc:
                logger.warning("Redis unavailable (%s); falling back to in-memory LRU cache.", exc)
        elif url and redis is None:
            logger.warning("REDIS_URL is set, but 'redis' package is not installed; using in-memory LRU cache.")

    @staticmethod
    def normalize_key(namespace: str, raw_key: str) -> str:
        cleaned = " ".join(raw_key.strip().lower().split())
        return f"odyssey:{namespace}:{cleaned}"

    def get(self, namespace: str, raw_key: str) -> Optional[Any]:
        key = self.normalize_key(namespace, raw_key)
        if self._redis_client is not None:
            try:
                payload = self._redis_client.get(key)
                with self._lock:
                    if payload is not None:
                        self._hits += 1
                        return json.loads(payload)
                    self._misses += 1
                    return None
            except Exception as exc:
                logger.warning("Redis GET failed (%s); falling back to memory.", exc)

        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                self._misses += 1
                return None
            self._store.move_to_end(key)
            self._hits += 1
            return value

    def set(self, namespace: str, raw_key: str, value: Any, ttl_seconds: int) -> None:
        key = self.normalize_key(namespace, raw_key)
        if self._redis_client is not None:
            try:
                self._redis_client.setex(key, ttl_seconds, json.dumps(value))
                return
            except Exception as exc:
                logger.warning("Redis SET failed (%s); storing in memory.", exc)

        expires_at = time.monotonic() + ttl_seconds
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, value)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            hit_rate = round(self._hits / total, 4) if total > 0 else 0.0
            return {
                "backend": self.backend,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": hit_rate,
                "memory_entries": len(self._store),
                "max_size": self.max_size,
            }
