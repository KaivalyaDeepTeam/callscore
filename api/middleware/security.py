"""
Security middleware for production SaaS deployment.

Uses dependency injection for Redis service instead of global state.
"""

from __future__ import annotations

import logging
from typing import Callable

from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from api.middleware.metrics import record_rate_limit_hit
from api.services.redis_service import get_redis_service

logger = logging.getLogger(__name__)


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

    Uses injected Redis service instead of global state.
    Falls back to in-memory storage if Redis is unavailable.
    """

    def __init__(self, app, requests_per_minute: int = 60):
        super().__init__(app)
        self.requests_per_minute = requests_per_minute
        self.window = 60  # 1 minute window
        self._redis_service = None

    @property
    def redis_service(self):
        """Lazy load Redis service."""
        if self._redis_service is None:
            self._redis_service = get_redis_service()
        return self._redis_service

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Skip rate limiting for health checks and metrics
        if request.url.path in ("/health", "/metrics"):
            return await call_next(request)

        # Get client identifier (IP or API key)
        client_id = request.client.host if request.client else "unknown"
        api_key = request.headers.get("X-API-Key", "")
        if api_key:
            client_id = api_key[:16]  # Use key prefix

        # Check rate limit using injected Redis service
        is_allowed, retry_after = self.redis_service.check_rate_limit(
            client_id=client_id,
            limit=self.requests_per_minute,
            window=self.window
        )

        if not is_allowed:
            # Record rate limit hit metric
            record_rate_limit_hit(request.url.path)
            logger.warning(
                "Rate limit exceeded",
                extra={
                    "client_id": client_id[:16] if len(client_id) > 16 else client_id,
                    "path": request.url.path,
                    "retry_after": retry_after,
                }
            )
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
