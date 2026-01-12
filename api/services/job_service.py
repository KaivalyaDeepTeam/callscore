"""
Job management service.
"""

from datetime import datetime, timedelta
from typing import Optional
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from api.config import get_settings
from api.db.models import Job

settings = get_settings()


class JobService:
    """Service for managing processing jobs."""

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
