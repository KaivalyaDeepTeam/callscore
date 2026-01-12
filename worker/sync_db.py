"""
Synchronous database operations for Celery worker.

Uses psycopg2 (sync) instead of asyncpg to avoid event loop conflicts.
"""

import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import psycopg2
from psycopg2.extras import RealDictCursor, Json

logger = logging.getLogger(__name__)


def get_sync_db_url() -> str:
    """Get sync database URL from environment or settings."""
    # Try to get from environment first
    db_url = os.environ.get("DATABASE_URL", "")

    if not db_url:
        # Fallback to loading from settings
        try:
            from api.config import get_settings
            db_url = get_settings().database_url
        except Exception:
            db_url = "postgresql+asyncpg://user:pass@localhost:5432/sales_audit"

    # Convert asyncpg URL to psycopg2 format
    # postgresql+asyncpg://user:pass@host:port/db -> postgresql://user:pass@host:port/db
    if "+asyncpg" in db_url:
        db_url = db_url.replace("+asyncpg", "")

    return db_url


@contextmanager
def get_sync_connection():
    """Get a synchronous database connection."""
    db_url = get_sync_db_url()
    conn = psycopg2.connect(db_url)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def update_job_status_sync(
    job_id: str,
    status: str,
    progress: Optional[int] = None,
    stage: Optional[str] = None,
    error: Optional[str] = None,
    result: Optional[Dict[str, Any]] = None,
    processing_time: Optional[float] = None,
) -> bool:
    """
    Update job status in database using synchronous connection.

    Returns True if update succeeded, False otherwise.
    """
    try:
        with get_sync_connection() as conn:
            with conn.cursor() as cur:
                now = datetime.now(timezone.utc)

                if result is not None:
                    # Job completed with result
                    cur.execute(
                        """
                        UPDATE jobs
                        SET status = %s,
                            progress = %s,
                            result = %s,
                            completed_at = %s,
                            processing_time_seconds = %s
                        WHERE id = %s
                        """,
                        (
                            "completed",
                            100,
                            Json(result),
                            now,
                            processing_time,
                            job_id,
                        ),
                    )
                elif error is not None:
                    # Job failed with error
                    cur.execute(
                        """
                        UPDATE jobs
                        SET status = %s,
                            error_message = %s,
                            completed_at = %s
                        WHERE id = %s
                        """,
                        ("failed", error, now, job_id),
                    )
                else:
                    # Progress update
                    # Set started_at on first processing update
                    cur.execute(
                        """
                        UPDATE jobs
                        SET status = %s,
                            progress = COALESCE(%s, progress),
                            stage = COALESCE(%s, stage),
                            started_at = COALESCE(started_at, %s)
                        WHERE id = %s
                        """,
                        (status, progress, stage, now, job_id),
                    )

                logger.debug(f"Updated job {job_id}: status={status}, progress={progress}, stage={stage}")
                return True

    except Exception as e:
        logger.error(f"Failed to update job status for {job_id}: {e}")
        return False


def get_job_status_sync(job_id: str) -> Optional[Dict[str, Any]]:
    """Get job status from database."""
    try:
        with get_sync_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT id, status, progress, stage, error_message,
                           created_at, started_at, completed_at
                    FROM jobs WHERE id = %s
                    """,
                    (job_id,),
                )
                row = cur.fetchone()
                return dict(row) if row else None
    except Exception as e:
        logger.error(f"Failed to get job status for {job_id}: {e}")
        return None
