"""
Redis service manager with dependency injection.

Replaces global state with a proper service class that can be injected.
Provides connection pooling, health checks, and graceful fallback.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Optional, AsyncGenerator

logger = logging.getLogger(__name__)


@dataclass
class RedisHealth:
    """Redis health status."""
    available: bool
    latency_ms: Optional[float] = None
    error: Optional[str] = None
    last_check: float = field(default_factory=time.time)


class RedisService:
    """
    Production-ready Redis service with dependency injection support.

    Features:
    - Connection pooling
    - Health checks
    - Graceful fallback to in-memory storage
    - Thread-safe rate limiting
    """

    def __init__(
        self,
        redis_url: str,
        socket_connect_timeout: float = 1.0,
        socket_timeout: float = 1.0,
        max_connections: int = 50,
        health_check_interval: float = 30.0
    ):
        """
        Initialize Redis service.

        Args:
            redis_url: Redis connection URL
            socket_connect_timeout: Connection timeout in seconds
            socket_timeout: Socket operation timeout in seconds
            max_connections: Maximum connections in pool
            health_check_interval: Seconds between health checks
        """
        self._redis_url = redis_url
        self._socket_connect_timeout = socket_connect_timeout
        self._socket_timeout = socket_timeout
        self._max_connections = max_connections
        self._health_check_interval = health_check_interval

        self._client: Optional["redis.Redis"] = None
        self._async_client: Optional["redis.asyncio.Redis"] = None
        self._available: Optional[bool] = None
        self._health: RedisHealth = RedisHealth(available=False)
        self._last_health_check: float = 0

        # Fallback in-memory storage
        self._fallback_storage: dict = defaultdict(list)
        self._fallback_last_cleanup: float = 0
        self._FALLBACK_CLEANUP_INTERVAL: int = 300

    def get_sync_client(self) -> Optional["redis.Redis"]:
        """
        Get synchronous Redis client.

        Returns:
            Redis client or None if unavailable
        """
        if self._available is False and not self._should_retry_connection():
            return None

        if self._client is not None:
            return self._client

        try:
            import redis
            self._client = redis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=self._socket_connect_timeout,
                socket_timeout=self._socket_timeout,
                max_connections=self._max_connections,
            )
            self._client.ping()
            self._available = True
            self._health = RedisHealth(available=True)
            logger.info("Redis sync client connected")
            return self._client
        except Exception as e:
            logger.warning(f"Redis unavailable: {e}")
            self._available = False
            self._health = RedisHealth(available=False, error=str(e))
            self._last_health_check = time.time()
            return None

    async def get_async_client(self) -> Optional["redis.asyncio.Redis"]:
        """
        Get asynchronous Redis client.

        Returns:
            Async Redis client or None if unavailable
        """
        if self._available is False and not self._should_retry_connection():
            return None

        if self._async_client is not None:
            return self._async_client

        try:
            import redis.asyncio as aioredis
            self._async_client = aioredis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=self._socket_connect_timeout,
                socket_timeout=self._socket_timeout,
                max_connections=self._max_connections,
            )
            await self._async_client.ping()
            self._available = True
            self._health = RedisHealth(available=True)
            logger.info("Redis async client connected")
            return self._async_client
        except Exception as e:
            logger.warning(f"Redis async unavailable: {e}")
            self._available = False
            self._health = RedisHealth(available=False, error=str(e))
            self._last_health_check = time.time()
            return None

    def _should_retry_connection(self) -> bool:
        """Check if enough time has passed to retry connection."""
        return time.time() - self._last_health_check > self._health_check_interval

    @property
    def is_available(self) -> bool:
        """Check if Redis is available."""
        return self._available is True

    async def health_check(self) -> RedisHealth:
        """
        Perform async health check.

        Returns:
            RedisHealth with current status
        """
        start = time.time()
        try:
            client = await self.get_async_client()
            if client:
                await client.ping()
                latency = (time.time() - start) * 1000
                self._health = RedisHealth(available=True, latency_ms=latency)
            else:
                self._health = RedisHealth(available=False, error="Client unavailable")
        except Exception as e:
            self._health = RedisHealth(available=False, error=str(e))

        self._last_health_check = time.time()
        return self._health

    def health_check_sync(self) -> RedisHealth:
        """
        Perform synchronous health check.

        Returns:
            RedisHealth with current status
        """
        start = time.time()
        try:
            client = self.get_sync_client()
            if client:
                client.ping()
                latency = (time.time() - start) * 1000
                self._health = RedisHealth(available=True, latency_ms=latency)
            else:
                self._health = RedisHealth(available=False, error="Client unavailable")
        except Exception as e:
            self._health = RedisHealth(available=False, error=str(e))

        self._last_health_check = time.time()
        return self._health

    # === Rate Limiting Methods ===

    def check_rate_limit(
        self,
        client_id: str,
        limit: int,
        window: int = 60
    ) -> tuple[bool, int]:
        """
        Check rate limit using Redis sliding window.

        Falls back to in-memory storage if Redis is unavailable.

        Args:
            client_id: Client identifier
            limit: Maximum requests per window
            window: Window size in seconds

        Returns:
            Tuple of (is_allowed, retry_after_seconds)
        """
        redis_client = self.get_sync_client()
        if redis_client:
            try:
                return self._check_rate_limit_redis(client_id, limit, window, redis_client)
            except Exception as e:
                logger.warning(f"Redis rate limit check failed: {e}")

        return self._check_rate_limit_memory(client_id, limit, window)

    def _check_rate_limit_redis(
        self,
        client_id: str,
        limit: int,
        window: int,
        redis_client
    ) -> tuple[bool, int]:
        """Check rate limit using Redis sliding window."""
        key = f"ratelimit:{client_id}"
        current_time = time.time()
        window_start = current_time - window

        pipe = redis_client.pipeline()
        pipe.zremrangebyscore(key, 0, window_start)
        pipe.zcard(key)
        pipe.zadd(key, {str(current_time): current_time})
        pipe.expire(key, window + 1)

        results = pipe.execute()
        request_count = results[1]

        if request_count >= limit:
            oldest = redis_client.zrange(key, 0, 0, withscores=True)
            if oldest:
                retry_after = int(window - (current_time - oldest[0][1]))
            else:
                retry_after = window
            return False, max(1, retry_after)

        return True, 0

    def _check_rate_limit_memory(
        self,
        client_id: str,
        limit: int,
        window: int
    ) -> tuple[bool, int]:
        """Check rate limit using in-memory storage (fallback)."""
        current_time = time.time()
        window_start = current_time - window

        # Periodic cleanup
        if current_time - self._fallback_last_cleanup > self._FALLBACK_CLEANUP_INTERVAL:
            keys_to_delete = []
            for key, timestamps in self._fallback_storage.items():
                self._fallback_storage[key] = [t for t in timestamps if t > window_start]
                if not self._fallback_storage[key]:
                    keys_to_delete.append(key)
            for key in keys_to_delete:
                del self._fallback_storage[key]
            self._fallback_last_cleanup = current_time

        # Clean old entries for this client
        self._fallback_storage[client_id] = [
            t for t in self._fallback_storage[client_id] if t > window_start
        ]

        # Check if over limit
        if len(self._fallback_storage[client_id]) >= limit:
            oldest = self._fallback_storage[client_id][0]
            retry_after = int(window - (current_time - oldest))
            return False, max(1, retry_after)

        # Record request
        self._fallback_storage[client_id].append(current_time)
        return True, 0

    # === Caching Methods ===

    async def get_cached(self, key: str) -> Optional[str]:
        """Get cached value."""
        client = await self.get_async_client()
        if client:
            try:
                return await client.get(key)
            except Exception as e:
                logger.warning(f"Redis get failed: {e}")
        return None

    async def set_cached(
        self,
        key: str,
        value: str,
        ttl: int = 3600
    ) -> bool:
        """Set cached value with TTL."""
        client = await self.get_async_client()
        if client:
            try:
                await client.setex(key, ttl, value)
                return True
            except Exception as e:
                logger.warning(f"Redis set failed: {e}")
        return False

    async def delete_cached(self, key: str) -> bool:
        """Delete cached value."""
        client = await self.get_async_client()
        if client:
            try:
                await client.delete(key)
                return True
            except Exception as e:
                logger.warning(f"Redis delete failed: {e}")
        return False

    # === Idempotency Methods ===

    async def check_idempotency(
        self,
        idempotency_key: str,
        ttl: int = 86400
    ) -> Optional[str]:
        """
        Check if an idempotency key exists.

        Args:
            idempotency_key: Unique key for the operation
            ttl: Time-to-live in seconds

        Returns:
            Cached result if exists, None otherwise
        """
        return await self.get_cached(f"idempotency:{idempotency_key}")

    async def set_idempotency(
        self,
        idempotency_key: str,
        result: str,
        ttl: int = 86400
    ) -> bool:
        """
        Set idempotency result.

        Args:
            idempotency_key: Unique key for the operation
            result: Result to cache
            ttl: Time-to-live in seconds

        Returns:
            True if successful
        """
        return await self.set_cached(f"idempotency:{idempotency_key}", result, ttl)

    async def close(self):
        """Close Redis connections."""
        if self._async_client:
            await self._async_client.close()
            self._async_client = None
        if self._client:
            self._client.close()
            self._client = None
        logger.info("Redis connections closed")


# Singleton instance for dependency injection
_redis_service: Optional[RedisService] = None


def get_redis_service() -> RedisService:
    """
    Get or create Redis service instance.

    Used for FastAPI dependency injection.
    """
    global _redis_service
    if _redis_service is None:
        from api.config import get_settings
        settings = get_settings()
        _redis_service = RedisService(redis_url=settings.redis_url)
    return _redis_service


async def init_redis_service() -> RedisService:
    """Initialize Redis service at startup."""
    service = get_redis_service()
    await service.health_check()
    return service


async def close_redis_service():
    """Close Redis service at shutdown."""
    global _redis_service
    if _redis_service:
        await _redis_service.close()
        _redis_service = None
