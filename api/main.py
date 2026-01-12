"""
Sales AI Assistant API - Main FastAPI Application.

A protected API for audio transcription and sales call auditing.

Production-ready with:
- Dependency injection (no global state)
- Proper lifecycle management
- Structured logging
- Circuit breakers for external services
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.config import get_settings, validate_settings
from api.db.database import close_db, init_db
from api.middleware.logging import RequestLoggingMiddleware, setup_json_logging, get_correlation_id
from api.middleware.metrics import create_instrumentator
from api.middleware.security import RateLimitMiddleware, SecurityMiddleware
from api.routers import health, process, results, status
from api.services.redis_service import init_redis_service, close_redis_service

settings = get_settings()

# Configure structured JSON logging
log_level = "DEBUG" if settings.debug else "INFO"
setup_json_logging(level=log_level, service_name="callscore-api")
logger = logging.getLogger(__name__)


@dataclass
class AppState:
    """Application state container - replaces global variables."""
    cleanup_task: Optional[asyncio.Task] = None


async def periodic_cleanup():
    """Background task to cleanup old files periodically."""
    from api.services.storage_service import storage_service

    while True:
        try:
            await asyncio.sleep(3600)  # Run every hour
            deleted = await storage_service.cleanup_old_files()
            if deleted > 0:
                logger.info("Cleanup completed", extra={"deleted_files": deleted})
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error("Cleanup task error", extra={"error": str(e)}, exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.

    Handles startup and shutdown with proper resource management.
    Uses AppState to avoid global variables.
    """
    # Store state in app.state for access across the application
    app.state.app_state = AppState()

    # Validate configuration on startup
    try:
        validate_settings(settings)
        logger.info("Configuration validated successfully")
    except ValueError as e:
        logger.error("Configuration validation failed", extra={"error": str(e)})
        raise

    # Startup
    logger.info("Starting Sales AI Assistant API", extra={
        "version": settings.api_version,
        "debug": settings.debug,
    })

    # Initialize database
    await init_db()
    logger.info("Database initialized")

    # Initialize Redis service
    try:
        redis_service = await init_redis_service()
        logger.info("Redis service initialized", extra={"available": redis_service.is_available})
    except Exception as e:
        logger.warning(f"Redis initialization failed (non-fatal): {e}")

    # Start background cleanup task
    app.state.app_state.cleanup_task = asyncio.create_task(periodic_cleanup())
    logger.info("Background cleanup task started")

    yield

    # Shutdown
    logger.info("Shutting down...")

    # Cancel cleanup task
    if app.state.app_state.cleanup_task:
        app.state.app_state.cleanup_task.cancel()
        try:
            await app.state.app_state.cleanup_task
        except asyncio.CancelledError:
            pass
        logger.info("Cleanup task cancelled")

    # Close Redis connections
    await close_redis_service()
    logger.info("Redis connections closed")

    # Close database connections
    await close_db()
    logger.info("Database connections closed")


# Create FastAPI application
app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description=settings.api_description,
    lifespan=lifespan,
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None,
    openapi_url="/openapi.json" if settings.debug else None,
)

# Initialize Prometheus metrics instrumentation (requires Python 3.9+)
instrumentator = create_instrumentator()
if instrumentator is not None:
    instrumentator.instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)

# Add middleware (order matters - first added = last executed)
# Request logging should be outermost to capture all requests
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(SecurityMiddleware)
app.add_middleware(RateLimitMiddleware, requests_per_minute=settings.rate_limit_per_minute)

# Add CORS middleware
# In production, configure CORS_ORIGINS environment variable with comma-separated domains
cors_origins = (
    settings.cors_origins.split(",") if settings.cors_origins
    else (["*"] if settings.debug else [])
)

if not cors_origins and not settings.debug:
    logger.warning(
        "CORS not configured",
        extra={"hint": "Set CORS_ORIGINS environment variable for production"}
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["X-API-Key", "Content-Type", "X-Request-ID"],
)


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle uncaught exceptions."""
    correlation_id = get_correlation_id()
    logger.exception(
        "Unhandled exception",
        extra={
            "error": str(exc),
            "error_type": type(exc).__name__,
            "path": request.url.path,
            "correlation_id": correlation_id,
        }
    )

    if settings.debug:
        return JSONResponse(
            status_code=500,
            content={
                "detail": str(exc),
                "type": type(exc).__name__,
                "correlation_id": correlation_id,
            },
        )

    # In production, don't expose error details
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "correlation_id": correlation_id,
        },
    )


# Include routers
app.include_router(health.router)
app.include_router(process.router)
app.include_router(status.router)
app.include_router(results.router)


def main():
    """Run the API server."""
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=settings.host,
        port=settings.port,
        workers=settings.workers,
        reload=settings.debug,
    )


if __name__ == "__main__":
    main()
