"""
Sales AI Assistant API - Main FastAPI Application.

A protected API for audio transcription and sales call auditing.
"""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.config import get_settings
from api.db.database import close_db, init_db
from api.middleware.security import RateLimitMiddleware, SecurityMiddleware
from api.routers import health, process, results, status

settings = get_settings()

# Background task handle
_cleanup_task = None

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def periodic_cleanup():
    """Background task to cleanup old files periodically."""
    from api.services.storage_service import storage_service

    while True:
        try:
            await asyncio.sleep(3600)  # Run every hour
            deleted = await storage_service.cleanup_old_files()
            if deleted > 0:
                logger.info(f"Cleanup: removed {deleted} expired files")
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Cleanup task error: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global _cleanup_task

    # Startup
    logger.info("Starting Sales AI Assistant API...")
    await init_db()
    logger.info("Database initialized")

    # Start background cleanup task
    _cleanup_task = asyncio.create_task(periodic_cleanup())
    logger.info("Background cleanup task started")

    yield

    # Shutdown
    logger.info("Shutting down...")
    if _cleanup_task:
        _cleanup_task.cancel()
        try:
            await _cleanup_task
        except asyncio.CancelledError:
            pass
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

# Add security middleware (order matters - first added = last executed)
app.add_middleware(SecurityMiddleware)
app.add_middleware(RateLimitMiddleware, requests_per_minute=settings.rate_limit_per_minute)

# Add CORS middleware
# In production, configure CORS_ORIGINS environment variable with comma-separated domains
cors_origins = (
    settings.cors_origins.split(",") if settings.cors_origins
    else (["*"] if settings.debug else [])
)
if not cors_origins and not settings.debug:
    logger.warning("CORS_ORIGINS not configured and DEBUG=false. CORS will block all cross-origin requests.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["X-API-Key", "Content-Type"],
)


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle uncaught exceptions."""
    logger.exception(f"Unhandled exception: {exc}")

    if settings.debug:
        return JSONResponse(
            status_code=500,
            content={"detail": str(exc), "type": type(exc).__name__},
        )

    # In production, don't expose error details
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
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
