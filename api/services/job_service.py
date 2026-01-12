"""
Job management service.

Production-ready with:
- Result caching for duplicate prevention
- File hash-based deduplication
- Async-first design
"""

import hashlib
import json
import logging
from datetime import datetime, timedelta
from typing import Optional
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from api.config import get_settings
from api.db.models import Job

logger = logging.getLogger(__name__)
settings = get_settings()


# Try to import Redis service for caching
try:
    from api.services.redis_service import get_redis_service
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False


class JobService:
    """
    Service for managing processing jobs.

    Features:
    - Job lifecycle management
    - Result caching for duplicate prevention
    - File hash-based deduplication
    """

    # Cache TTL for results (24 hours)
    RESULT_CACHE_TTL = 86400

    def _get_file_hash(self, file_path: str) -> str:
        """Compute SHA256 hash of file for deduplication."""
        sha256_hash = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for byte_block in iter(lambda: f.read(65536), b""):
                    sha256_hash.update(byte_block)
            return sha256_hash.hexdigest()
        except Exception as e:
            logger.warning(f"Failed to compute file hash: {e}")
            return ""

    def _get_cache_key(self, file_hash: str, options: dict) -> str:
        """Generate cache key from file hash and options."""
        # Include relevant options in cache key
        relevant_options = {
            "romanize": options.get("romanize", False),
            "run_audit": options.get("run_audit", True),
            "audit_model": options.get("audit_model", "o1"),
        }
        options_hash = hashlib.md5(
            json.dumps(relevant_options, sort_keys=True).encode()
        ).hexdigest()[:8]
        return f"job_result:{file_hash}:{options_hash}"

    async def check_cached_result(
        self,
        file_path: str,
        options: dict
    ) -> Optional[dict]:
        """
        Check if a result already exists in cache for this file+options.

        Args:
            file_path: Path to the audio file
            options: Processing options

        Returns:
            Cached result if found, None otherwise
        """
        if not REDIS_AVAILABLE:
            return None

        file_hash = self._get_file_hash(file_path)
        if not file_hash:
            return None

        cache_key = self._get_cache_key(file_hash, options)

        try:
            redis = get_redis_service()
            cached = await redis.get_cached(cache_key)
            if cached:
                logger.info(f"Cache hit for file hash {file_hash[:16]}...")
                return json.loads(cached)
        except Exception as e:
            logger.warning(f"Cache lookup failed: {e}")

        return None

    async def cache_result(
        self,
        file_path: str,
        options: dict,
        result: dict
    ) -> bool:
        """
        Cache a processing result for future deduplication.

        Args:
            file_path: Path to the audio file
            options: Processing options
            result: Processing result to cache

        Returns:
            True if cached successfully
        """
        if not REDIS_AVAILABLE:
            return False

        file_hash = self._get_file_hash(file_path)
        if not file_hash:
            return False

        cache_key = self._get_cache_key(file_hash, options)

        try:
            redis = get_redis_service()
            success = await redis.set_cached(
                cache_key,
                json.dumps(result),
                ttl=self.RESULT_CACHE_TTL
            )
            if success:
                logger.info(f"Cached result for file hash {file_hash[:16]}...")
            return success
        except Exception as e:
            logger.warning(f"Cache write failed: {e}")
            return False

    async def create_job(
        self,
        db: AsyncSession,
        api_key_id: UUID,
        original_filename: str,
        file_path: str,
        file_size_bytes: int,
        options: dict,
        metadata: Optional[dict] = None,
    ) -> Job:
        """Create a new processing job."""
        job = Job(
            api_key_id=api_key_id,
            original_filename=original_filename,
            file_path=file_path,
            file_size_bytes=file_size_bytes,
            options=options,
            call_metadata=metadata or {},
            status="queued",
            progress=0,
            expires_at=datetime.utcnow() + timedelta(hours=settings.file_retention_hours),
        )

        db.add(job)
        await db.commit()
        await db.refresh(job)
        return job

    async def get_job(
        self,
        db: AsyncSession,
        job_id: UUID,
        api_key_id: Optional[UUID] = None,
    ) -> Optional[Job]:
        """Get a job by ID, optionally filtering by API key."""
        query = select(Job).where(Job.id == job_id)
        if api_key_id:
            query = query.where(Job.api_key_id == api_key_id)

        result = await db.execute(query)
        return result.scalar_one_or_none()

    async def update_job_status(
        self,
        db: AsyncSession,
        job_id: UUID,
        status: str,
        progress: Optional[int] = None,
        stage: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> bool:
        """Update job status."""
        values = {"status": status}

        if progress is not None:
            values["progress"] = progress
        if stage is not None:
            values["stage"] = stage
        if error_message is not None:
            values["error_message"] = error_message

        if status == "processing" and "started_at" not in values:
            values["started_at"] = datetime.utcnow()
        elif status in ("completed", "failed"):
            values["completed_at"] = datetime.utcnow()

        result = await db.execute(
            update(Job).where(Job.id == job_id).values(**values)
        )
        await db.commit()
        return result.rowcount > 0

    async def set_job_result(
        self,
        db: AsyncSession,
        job_id: UUID,
        result: dict,
        processing_time_seconds: Optional[float] = None,
        audio_duration_seconds: Optional[float] = None,
    ) -> bool:
        """Set the job result."""
        values = {
            "result": result,
            "status": "completed",
            "progress": 100,
            "completed_at": datetime.utcnow(),
        }

        if processing_time_seconds is not None:
            values["processing_time_seconds"] = processing_time_seconds
        if audio_duration_seconds is not None:
            values["audio_duration_seconds"] = audio_duration_seconds

        result_db = await db.execute(
            update(Job).where(Job.id == job_id).values(**values)
        )
        await db.commit()
        return result_db.rowcount > 0

    async def set_job_failed(
        self,
        db: AsyncSession,
        job_id: UUID,
        error_message: str,
    ) -> bool:
        """Mark a job as failed."""
        result = await db.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(
                status="failed",
                error_message=error_message,
                completed_at=datetime.utcnow(),
            )
        )
        await db.commit()
        return result.rowcount > 0

    async def set_celery_task_id(
        self,
        db: AsyncSession,
        job_id: UUID,
        celery_task_id: str,
    ) -> bool:
        """Set the Celery task ID for a job."""
        result = await db.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(celery_task_id=celery_task_id)
        )
        await db.commit()
        return result.rowcount > 0


# Singleton instance
job_service = JobService()
