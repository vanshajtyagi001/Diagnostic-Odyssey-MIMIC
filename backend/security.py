"""Rate limiting, optional API key authentication, and input guards.

Uses Redis (when an active Redis client is available from HybridTTLCache) for
distributed sliding-window rate limiting across multiple API replicas, and
falls back automatically to a thread-safe in-memory sliding window.
"""

from collections import deque
import hmac
import logging
import threading
import time
import uuid
from typing import Any, Deque, Dict, Optional, Tuple

from fastapi import HTTPException, Request

logger = logging.getLogger("diagnostic_odyssey.security")


class SlidingWindowRateLimiter:
    """Sliding-window rate limiter backed by Redis sorted sets or memory."""

    def __init__(
        self,
        max_requests: int = 20,
        window_seconds: int = 60,
        redis_client: Optional[Any] = None,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._redis = redis_client
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = {}
        self.limited_total = 0

    def allow(self, key: str) -> Tuple[bool, int, int]:
        """Returns (allowed, remaining, retry_after_seconds)."""
        if self.max_requests <= 0 or self.window_seconds <= 0:
            return True, 0, 0

        if self._redis is not None:
            try:
                return self._allow_redis(key)
            except Exception as exc:
                logger.warning("Redis rate limit check failed (%s); falling back to memory.", exc)

        return self._allow_memory(key)

    def _allow_redis(self, key: str) -> Tuple[bool, int, int]:
        redis_key = f"odyssey:rl:{key}"
        now = time.time()
        cutoff = now - self.window_seconds
        member = f"{now:.6f}:{uuid.uuid4().hex[:8]}"

        pipe = self._redis.pipeline()
        pipe.zremrangebyscore(redis_key, 0, cutoff)
        pipe.zcard(redis_key)
        _, current_count = pipe.execute()

        if current_count >= self.max_requests:
            oldest = self._redis.zrange(redis_key, 0, 0, withscores=True)
            retry_after = (
                max(1, int(self.window_seconds - (now - oldest[0][1])) + 1)
                if oldest
                else self.window_seconds
            )
            with self._lock:
                self.limited_total += 1
            return False, 0, retry_after

        pipe = self._redis.pipeline()
        pipe.zadd(redis_key, {member: now})
        pipe.expire(redis_key, self.window_seconds + 1)
        pipe.execute()
        remaining = max(0, self.max_requests - current_count - 1)
        return True, remaining, 0

    def _allow_memory(self, key: str) -> Tuple[bool, int, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                self.limited_total += 1
                return False, 0, retry_after

            bucket.append(now)
            remaining = max(0, self.max_requests - len(bucket))
            return True, remaining, 0


def get_client_ip(request: Request) -> str:
    """Extracts client IP, respecting X-Forwarded-For behind a reverse proxy."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def verify_api_key(request: Request, configured_key: str) -> None:
    """Enforces X-API-Key header with constant-time comparison when API_AUTH_KEY is set."""
    if not configured_key:
        return
    provided = request.headers.get("x-api-key", "")
    if not provided or not hmac.compare_digest(provided, configured_key):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
