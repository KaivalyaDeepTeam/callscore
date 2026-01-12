"""
Health check endpoint.
"""

import logging
from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from api.config import get_settings
from api.db.database import get_db

router = APIRouter(tags=["Health"])
settings = get_settings()
logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    database: str
    redis: str
    celery: str
    openai: str


class DetailedHealthResponse(HealthResponse):
    """Detailed health check response with error messages."""

    database_error: Optional[str] = None
    redis_error: Optional[str] = None
    celery_error: Optional[str] = None
    openai_error: Optional[str] = None


@router.get("/health", response_model=HealthResponse)
async def health_check(db: AsyncSession = Depends(get_db)) -> HealthResponse:
    """
    Check API health status.

    Returns status of API, database, Redis, Celery, and OpenAI connections.
    """
    # Check database
    db_status = "healthy"
    try:
        await db.execute(text("SELECT 1"))
    except Exception as e:
        db_status = "unhealthy"
        logger.error(f"Database health check failed: {e}")

    # Check Redis
    redis_status = "healthy"
    try:
        import redis

        r = redis.from_url(settings.redis_url, socket_connect_timeout=2)
        r.ping()
    except Exception as e:
        redis_status = "unhealthy"
        logger.error(f"Redis health check failed: {e}")

    # Check Celery (via Redis broker)
    celery_status = "healthy"
    try:
        import redis

        r = redis.from_url(settings.celery_broker_url, socket_connect_timeout=2)
        r.ping()
    except Exception as e:
        celery_status = "unhealthy"
        logger.error(f"Celery broker health check failed: {e}")

    # Check OpenAI API key is configured
    openai_status = "healthy"
    if not settings.openai_api_key:
        openai_status = "unconfigured"
        logger.warning("OpenAI API key not configured")

    # Calculate overall status
    statuses = [db_status, redis_status, celery_status]
    if all(s == "healthy" for s in statuses):
        overall_status = "healthy"
    elif any(s == "unhealthy" for s in statuses):
        overall_status = "unhealthy"
    else:
        overall_status = "degraded"

    return HealthResponse(
        status=overall_status,
        version=settings.api_version,
        database=db_status,
        redis=redis_status,
        celery=celery_status,
        openai=openai_status,
    )


@router.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": settings.api_title,
        "version": settings.api_version,
        "description": settings.api_description,
        "docs": "/docs",
    }
