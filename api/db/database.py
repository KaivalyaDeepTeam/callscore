"""
Database connection and session management.

Production-ready with:
- Connection pool monitoring
- Health checks
- Metrics collection
"""

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncGenerator, Optional

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import declarative_base
from sqlalchemy.pool import Pool

from api.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class PoolMetrics:
    """Database connection pool metrics."""
    pool_size: int
    checked_in: int
    checked_out: int
    overflow: int
    invalid: int
    max_overflow: int

    @property
    def available(self) -> int:
        """Number of available connections."""
        return self.checked_in

    @property
    def in_use(self) -> int:
        """Number of connections in use."""
        return self.checked_out

    @property
    def utilization(self) -> float:
        """Pool utilization percentage."""
        total = self.pool_size + self.max_overflow
        if total == 0:
            return 0.0
        return (self.checked_out / total) * 100

    def to_dict(self) -> dict:
        return {
            "pool_size": self.pool_size,
            "checked_in": self.checked_in,
            "checked_out": self.checked_out,
            "overflow": self.overflow,
            "invalid": self.invalid,
            "available": self.available,
            "in_use": self.in_use,
            "utilization_percent": round(self.utilization, 2),
        }


# Create async engine with conditional pool settings
# SQLite doesn't support pool_size/max_overflow
engine_kwargs = {"echo": settings.debug}
if settings.database_url.startswith("postgresql"):
    engine_kwargs["pool_size"] = settings.database_pool_size
    engine_kwargs["max_overflow"] = settings.database_max_overflow
    engine_kwargs["pool_pre_ping"] = True  # Verify connections before use
    engine_kwargs["pool_recycle"] = 3600  # Recycle connections after 1 hour

engine = create_async_engine(settings.database_url, **engine_kwargs)


# Connection pool event listeners for monitoring
@event.listens_for(Pool, "checkout")
def on_checkout(dbapi_conn, connection_record, connection_proxy):
    """Log when a connection is checked out from the pool."""
    logger.debug("Connection checked out from pool")


@event.listens_for(Pool, "checkin")
def on_checkin(dbapi_conn, connection_record):
    """Log when a connection is returned to the pool."""
    logger.debug("Connection returned to pool")


@event.listens_for(Pool, "invalidate")
def on_invalidate(dbapi_conn, connection_record, exception):
    """Log when a connection is invalidated."""
    logger.warning(f"Connection invalidated: {exception}")


# Create async session factory
async_session_maker = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

# Base class for models
Base = declarative_base()


def get_pool_metrics() -> Optional[PoolMetrics]:
    """
    Get current connection pool metrics.

    Returns:
        PoolMetrics object or None if pool is not available
    """
    sync_engine = engine.sync_engine
    pool = sync_engine.pool

    if pool is None:
        return None

    return PoolMetrics(
        pool_size=pool.size(),
        checked_in=pool.checkedin(),
        checked_out=pool.checkedout(),
        overflow=pool.overflow(),
        invalid=pool.invalidatedcount() if hasattr(pool, 'invalidatedcount') else 0,
        max_overflow=settings.database_max_overflow if settings.database_url.startswith("postgresql") else 0,
    )


async def init_db():
    """Initialize database tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def close_db():
    """Close database connections."""
    await engine.dispose()
    logger.info("Database connections disposed")


async def check_db_health() -> dict:
    """
    Check database health and return status.

    Returns:
        Dict with health status, latency, and pool metrics
    """
    import time

    result = {
        "status": "unhealthy",
        "latency_ms": None,
        "pool_metrics": None,
        "error": None,
    }

    try:
        start = time.time()
        async with async_session_maker() as session:
            await session.execute(text("SELECT 1"))
        latency = (time.time() - start) * 1000

        result["status"] = "healthy"
        result["latency_ms"] = round(latency, 2)

        # Get pool metrics
        metrics = get_pool_metrics()
        if metrics:
            result["pool_metrics"] = metrics.to_dict()

    except Exception as e:
        result["error"] = str(e)
        logger.error(f"Database health check failed: {e}")

    return result


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Dependency for getting database session."""
    async with async_session_maker() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


@asynccontextmanager
async def get_db_context() -> AsyncGenerator[AsyncSession, None]:
    """Context manager for database session (for use outside of FastAPI)."""
    async with async_session_maker() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
