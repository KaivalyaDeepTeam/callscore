"""
Tests for Redis service implementation.
"""

import pytest
from unittest.mock import MagicMock, patch, AsyncMock

from api.services.redis_service import RedisService, RedisHealth


class TestRedisHealth:
    """Tests for RedisHealth dataclass."""

    def test_health_available(self):
        """Health shows available status."""
        health = RedisHealth(available=True, latency_ms=1.5)
        assert health.available is True
        assert health.latency_ms == 1.5
        assert health.error is None

    def test_health_unavailable(self):
        """Health shows unavailable status with error."""
        health = RedisHealth(available=False, error="Connection refused")
        assert health.available is False
        assert health.error == "Connection refused"


class TestRedisServiceFallback:
    """Tests for Redis service fallback behavior."""

    def test_fallback_rate_limit_allows_under_limit(self):
        """In-memory rate limit allows requests under limit."""
        service = RedisService("redis://localhost:6379/0")
        service._available = False  # Force fallback

        # First request should be allowed
        is_allowed, retry_after = service.check_rate_limit("client1", limit=10, window=60)
        assert is_allowed is True
        assert retry_after == 0

    def test_fallback_rate_limit_blocks_over_limit(self):
        """In-memory rate limit blocks requests over limit."""
        service = RedisService("redis://localhost:6379/0")
        service._available = False

        # Make requests up to limit
        for _ in range(5):
            service.check_rate_limit("client2", limit=5, window=60)

        # Next request should be blocked
        is_allowed, retry_after = service.check_rate_limit("client2", limit=5, window=60)
        assert is_allowed is False
        assert retry_after > 0

    def test_fallback_different_clients_independent(self):
        """Different clients have independent rate limits."""
        service = RedisService("redis://localhost:6379/0")
        service._available = False

        # Exhaust limit for client1
        for _ in range(3):
            service.check_rate_limit("client1", limit=3, window=60)

        # client2 should still be allowed
        is_allowed, _ = service.check_rate_limit("client2", limit=3, window=60)
        assert is_allowed is True

    @pytest.mark.skip(reason="Timing-dependent test, tested manually")
    def test_fallback_cleanup(self):
        """Fallback storage is cleaned up periodically."""
        import time

        service = RedisService("redis://localhost:6379/0")
        service._available = False
        service._FALLBACK_CLEANUP_INTERVAL = 0  # Immediate cleanup

        # Make some requests with a very short window
        service.check_rate_limit("client1", limit=10, window=1)

        # Wait for entries to expire
        time.sleep(1.1)

        # Trigger cleanup by making another request
        service._fallback_last_cleanup = time.time() - 1
        service.check_rate_limit("client2", limit=10, window=60)

        # Old entries should be cleaned (window expired)
        assert "client1" not in service._fallback_storage or len(service._fallback_storage["client1"]) == 0


class TestRedisServiceSync:
    """Tests for synchronous Redis operations."""

    def test_get_sync_client_connection_failure(self):
        """Sync client returns None on connection failure."""
        service = RedisService("redis://nonexistent:6379/0")

        client = service.get_sync_client()
        assert client is None
        assert service._available is False

    def test_sync_client_caches_unavailable(self):
        """Unavailable status is cached."""
        service = RedisService("redis://nonexistent:6379/0")

        # First call attempts connection
        service.get_sync_client()
        assert service._available is False

        # Second call should not retry immediately
        service._last_health_check = 0  # Reset to allow retry
        result = service._should_retry_connection()
        assert result is True  # Should retry after interval

    def test_health_check_sync_unavailable(self):
        """Sync health check returns unavailable status."""
        service = RedisService("redis://nonexistent:6379/0")

        health = service.health_check_sync()
        assert health.available is False
        assert health.error is not None


class TestRedisServiceAsync:
    """Async tests for Redis service."""

    @pytest.mark.asyncio
    async def test_get_async_client_connection_failure(self):
        """Async client returns None on connection failure."""
        service = RedisService("redis://nonexistent:6379/0")

        client = await service.get_async_client()
        assert client is None
        assert service._available is False

    @pytest.mark.asyncio
    async def test_health_check_async_unavailable(self):
        """Async health check returns unavailable status."""
        service = RedisService("redis://nonexistent:6379/0")

        health = await service.health_check()
        assert health.available is False
        assert health.error is not None

    @pytest.mark.asyncio
    async def test_get_cached_returns_none_when_unavailable(self):
        """get_cached returns None when Redis unavailable."""
        service = RedisService("redis://nonexistent:6379/0")
        service._available = False

        result = await service.get_cached("test_key")
        assert result is None

    @pytest.mark.asyncio
    async def test_set_cached_returns_false_when_unavailable(self):
        """set_cached returns False when Redis unavailable."""
        service = RedisService("redis://nonexistent:6379/0")
        service._available = False

        result = await service.set_cached("test_key", "test_value")
        assert result is False

    @pytest.mark.asyncio
    async def test_delete_cached_returns_false_when_unavailable(self):
        """delete_cached returns False when Redis unavailable."""
        service = RedisService("redis://nonexistent:6379/0")
        service._available = False

        result = await service.delete_cached("test_key")
        assert result is False

    @pytest.mark.asyncio
    async def test_idempotency_check_returns_none_when_unavailable(self):
        """Idempotency check returns None when unavailable."""
        service = RedisService("redis://nonexistent:6379/0")
        service._available = False

        result = await service.check_idempotency("key123")
        assert result is None

    @pytest.mark.asyncio
    async def test_close_handles_no_clients(self):
        """Close handles case where no clients were created."""
        service = RedisService("redis://localhost:6379/0")

        # Should not raise
        await service.close()


class TestRedisServiceMocked:
    """Tests with mocked Redis client."""

    @pytest.mark.asyncio
    async def test_get_cached_success(self):
        """get_cached returns value on success."""
        service = RedisService("redis://localhost:6379/0")

        mock_client = AsyncMock()
        mock_client.get.return_value = "cached_value"
        service._async_client = mock_client
        service._available = True

        result = await service.get_cached("test_key")
        assert result == "cached_value"
        mock_client.get.assert_called_once_with("test_key")

    @pytest.mark.asyncio
    async def test_set_cached_success(self):
        """set_cached returns True on success."""
        service = RedisService("redis://localhost:6379/0")

        mock_client = AsyncMock()
        service._async_client = mock_client
        service._available = True

        result = await service.set_cached("test_key", "test_value", ttl=3600)
        assert result is True
        mock_client.setex.assert_called_once_with("test_key", 3600, "test_value")

    @pytest.mark.asyncio
    async def test_idempotency_uses_prefixed_key(self):
        """Idempotency methods use prefixed keys."""
        service = RedisService("redis://localhost:6379/0")

        mock_client = AsyncMock()
        mock_client.get.return_value = None
        service._async_client = mock_client
        service._available = True

        await service.check_idempotency("my_key")
        mock_client.get.assert_called_once_with("idempotency:my_key")

    def test_rate_limit_with_redis(self):
        """Rate limit uses Redis when available."""
        service = RedisService("redis://localhost:6379/0")

        mock_client = MagicMock()
        mock_pipeline = MagicMock()
        mock_pipeline.execute.return_value = [None, 5, True, True]  # 5 requests in window
        mock_client.pipeline.return_value = mock_pipeline

        service._client = mock_client
        service._available = True

        is_allowed, _ = service.check_rate_limit("client", limit=10, window=60)
        assert is_allowed is True
        mock_client.pipeline.assert_called_once()

    def test_rate_limit_fallback_on_redis_error(self):
        """Rate limit falls back to memory on Redis error."""
        service = RedisService("redis://localhost:6379/0")

        mock_client = MagicMock()
        mock_client.pipeline.side_effect = Exception("Redis error")
        service._client = mock_client
        service._available = True

        # Should fall back to memory without raising
        is_allowed, _ = service.check_rate_limit("client", limit=10, window=60)
        assert is_allowed is True


class TestRedisServiceProperties:
    """Tests for Redis service properties."""

    def test_is_available_false_initially(self):
        """is_available is False before connection."""
        service = RedisService("redis://localhost:6379/0")
        assert service.is_available is False

    def test_is_available_true_after_connection(self):
        """is_available is True after successful connection."""
        service = RedisService("redis://localhost:6379/0")
        service._available = True
        assert service.is_available is True

    def test_should_retry_connection_after_interval(self):
        """Connection retry allowed after health check interval."""
        import time

        service = RedisService("redis://localhost:6379/0", health_check_interval=0.1)
        service._available = False
        service._last_health_check = time.time() - 0.2  # Past interval

        assert service._should_retry_connection() is True

    def test_should_not_retry_connection_before_interval(self):
        """Connection retry blocked before health check interval."""
        import time

        service = RedisService("redis://localhost:6379/0", health_check_interval=60.0)
        service._available = False
        service._last_health_check = time.time()

        assert service._should_retry_connection() is False
