"""
Structured logging middleware with correlation ID support.
"""

import logging
import sys
import time
import uuid
from contextvars import ContextVar
from typing import Callable, Optional

from fastapi import Request, Response
from pythonjsonlogger import jsonlogger
from starlette.middleware.base import BaseHTTPMiddleware

# Context variable for correlation ID (thread-safe for async)
correlation_id_var: ContextVar[Optional[str]] = ContextVar("correlation_id", default=None)


def get_correlation_id() -> Optional[str]:
    """Get the current correlation ID from context."""
    return correlation_id_var.get()


class CorrelationIdFilter(logging.Filter):
    """Logging filter that adds correlation_id to log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = get_correlation_id() or "-"
        return True


def setup_json_logging(
    level: str = "INFO",
    service_name: str = "callscore-api",
) -> logging.Logger:
    """
    Configure JSON structured logging for the application.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        service_name: Service name to include in all logs

    Returns:
        Configured root logger
    """
    # Create JSON formatter - note: we don't rename 'name' to avoid conflicts
    # when extra dicts contain 'name' field
    format_str = "%(asctime)s %(levelname)s %(name)s %(correlation_id)s %(message)s"
    formatter = jsonlogger.JsonFormatter(
        format_str,
        rename_fields={
            "asctime": "timestamp",
            "levelname": "level",
        },
        static_fields={"service": service_name},
        timestamp=True,
    )

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))

    # Remove existing handlers
    root_logger.handlers.clear()

    # Add JSON handler
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.addFilter(CorrelationIdFilter())
    root_logger.addHandler(handler)

    # Reduce noise from third-party libraries
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    return root_logger


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Middleware that:
    1. Generates or extracts correlation IDs
    2. Logs request/response information
    3. Adds correlation ID to response headers
    """

    SKIP_PATHS = {"/health", "/metrics", "/"}

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Skip logging for health checks and metrics
        if request.url.path in self.SKIP_PATHS:
            return await call_next(request)

        # Generate or extract correlation ID
        correlation_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        correlation_id_var.set(correlation_id)

        # Extract request info
        client_ip = self._get_client_ip(request)
        api_key_prefix = self._get_api_key_prefix(request)

        logger = logging.getLogger("api.request")
        start_time = time.perf_counter()

        # Log request
        logger.info(
            "Request started",
            extra={
                "method": request.method,
                "path": request.url.path,
                "client_ip": client_ip,
                "api_key_prefix": api_key_prefix,
            },
        )

        try:
            response = await call_next(request)
            duration_ms = (time.perf_counter() - start_time) * 1000

            # Log response
            logger.info(
                "Request completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": round(duration_ms, 2),
                    "client_ip": client_ip,
                },
            )

            # Add correlation ID to response headers
            response.headers["X-Request-ID"] = correlation_id

            return response

        except Exception as e:
            duration_ms = (time.perf_counter() - start_time) * 1000
            logger.error(
                "Request failed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "duration_ms": round(duration_ms, 2),
                    "client_ip": client_ip,
                    "error": str(e),
                },
                exc_info=True,
            )
            raise

        finally:
            # Clear correlation ID
            correlation_id_var.set(None)

    def _get_client_ip(self, request: Request) -> str:
        """Extract client IP, considering X-Forwarded-For header."""
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def _get_api_key_prefix(self, request: Request) -> str:
        """Extract API key prefix for logging (never log full key)."""
        api_key = request.headers.get("X-API-Key", "")
        if api_key and len(api_key) > 12:
            return api_key[:12] + "..."
        return "-"
