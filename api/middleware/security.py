"""
Security middleware for production SaaS deployment.
"""

import logging
import time
from collections import defaultdict
from typing import Callable, Optional

from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)

# Fallback in-memory storage (only used if Redis unavailable)
_fallback_rate_limit_storage: dict = defaultdict(list)
_fallback_last_cleanup: float = 0.0
_FALLBACK_CLEANUP_INTERVAL: int = 300  # Cleanup every 5 minutes

# Redis client singleton
_redis_client: Optional["redis.Redis"] = None
_redis_available: Optional[bool] = None


def _get_redis_client():
    """Get or create Redis client for rate limiting."""
    global _redis_client, _redis_available

    if _redis_available is False:
        return None

    if _redis_client is not None:
        return _redis_client

    try:
        import redis
        from api.config import get_settings
        settings = get_settings()

        _redis_client = redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=1,
            socket_timeout=1,
        )
        # Test connection
        _redis_client.ping()
        _redis_available = True
        logger.info("Redis rate limiting enabled")
        return _redis_client
    except Exception as e:
        logger.warning(f"Redis unavailable for rate limiting, using in-memory fallback: {e}")
        _redis_available = False
        return None


class SecurityMiddleware(BaseHTTPMiddleware):
    """
    Security middleware that:
    1. Strips sensitive headers
    2. Adds security headers
    3. Blocks suspicious requests
    4. Hides server information
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Block requests trying to access internal paths
        blocked_paths = [
            "/.env",
            "/.git",
            "/config",
            "/__pycache__",
            "/src",
            "/worker",
            "/api/db",
            "/api/services",
            "/.pyc",
        ]

        path = request.url.path.lower()
        for blocked in blocked_paths:
            if blocked in path:
                return JSONResponse(
                    status_code=status.HTTP_404_NOT_FOUND,
                    content={"detail": "Not found"},
                )

        # Process request
        response = await call_next(request)

        # Add security headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=()"

        # Remove headers that reveal server info
        if "Server" in response.headers:
            del response.headers["Server"]
        if "X-Powered-By" in response.headers:
            del response.headers["X-Powered-By"]

        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Rate limiting middleware with Redis support for distributed deployments.

    Falls back to in-memory storage if Redis is unavailable.
    """

    def __init__(self, app, requests_per_minute: int = 60):
        super().__init__(app)
        self.requests_per_minute = requests_per_minute
        self.window = 60  # 1 minute window

    def _check_rate_limit_redis(self, client_id: str, redis_client) -> tuple[bool, int]:
        """
        Check rate limit using Redis sliding window.

        Returns:
            Tuple of (is_allowed, retry_after_seconds)
        """
        key = f"ratelimit:{client_id}"
        current_time = time.time()
        window_start = current_time - self.window

        pipe = redis_client.pipeline()
        # Remove old entries
        pipe.zremrangebyscore(key, 0, window_start)
        # Count current requests
        pipe.zcard(key)
        # Add current request
        pipe.zadd(key, {str(current_time): current_time})
        # Set expiry on key
        pipe.expire(key, self.window + 1)

        results = pipe.execute()
        request_count = results[1]

        if request_count >= self.requests_per_minute:
            # Get oldest request time for retry_after calculation
            oldest = redis_client.zrange(key, 0, 0, withscores=True)
            if oldest:
                retry_after = int(self.window - (current_time - oldest[0][1]))
            else:
                retry_after = self.window
            return False, max(1, retry_after)

        return True, 0

    def _check_rate_limit_memory(self, client_id: str) -> tuple[bool, int]:
        """
        Check rate limit using in-memory storage (fallback).

        Returns:
            Tuple of (is_allowed, retry_after_seconds)
        """
        global _fallback_last_cleanup
        current_time = time.time()
        window_start = current_time - self.window

        # Periodic cleanup to prevent memory leak
        if current_time - _fallback_last_cleanup > _FALLBACK_CLEANUP_INTERVAL:
            keys_to_delete = []
            for key, timestamps in _fallback_rate_limit_storage.items():
                # Remove old timestamps
                _fallback_rate_limit_storage[key] = [t for t in timestamps if t > window_start]
                # Mark empty keys for deletion
                if not _fallback_rate_limit_storage[key]:
                    keys_to_delete.append(key)
            for key in keys_to_delete:
                del _fallback_rate_limit_storage[key]
            _fallback_last_cleanup = current_time

        # Clean old entries for this client
        _fallback_rate_limit_storage[client_id] = [
            t for t in _fallback_rate_limit_storage[client_id] if t > window_start
        ]

        # Check if over limit
        if len(_fallback_rate_limit_storage[client_id]) >= self.requests_per_minute:
            oldest = _fallback_rate_limit_storage[client_id][0]
            retry_after = int(self.window - (current_time - oldest))
            return False, max(1, retry_after)

        # Record request
        _fallback_rate_limit_storage[client_id].append(current_time)
        return True, 0

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Skip rate limiting for health checks
        if request.url.path == "/health":
            return await call_next(request)

        # Get client identifier (IP or API key)
        client_id = request.client.host if request.client else "unknown"
        api_key = request.headers.get("X-API-Key", "")
        if api_key:
            client_id = api_key[:16]  # Use key prefix

        # Check rate limit (prefer Redis, fallback to memory)
        redis_client = _get_redis_client()
        if redis_client:
            try:
                is_allowed, retry_after = self._check_rate_limit_redis(client_id, redis_client)
            except Exception as e:
                logger.warning(f"Redis rate limit check failed: {e}")
                is_allowed, retry_after = self._check_rate_limit_memory(client_id)
        else:
            is_allowed, retry_after = self._check_rate_limit_memory(client_id)

        if not is_allowed:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "detail": "Rate limit exceeded. Please slow down.",
                    "retry_after": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )

        return await call_next(request)


class IPWhitelistMiddleware(BaseHTTPMiddleware):
    """
    Optional IP whitelist middleware for additional security.

    Enable this if you want to restrict API access to specific IPs.
    """

    def __init__(self, app, allowed_ips: list[str] = None):
        super().__init__(app)
        self.allowed_ips = set(allowed_ips) if allowed_ips else None

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if self.allowed_ips is None:
            return await call_next(request)

        client_ip = request.client.host if request.client else None

        # Allow health checks from anywhere (for load balancers)
        if request.url.path == "/health":
            return await call_next(request)

        if client_ip not in self.allowed_ips:
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"detail": "Access denied"},
            )

        return await call_next(request)
