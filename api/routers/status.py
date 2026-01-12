"""
Job status endpoint.
"""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.database import get_db
from api.db.models import APIKey
from api.dependencies import get_api_key
from api.schemas.job import JobStatus
from api.services.job_service import job_service

router = APIRouter(prefix="/status", tags=["Status"])


@router.get(
    "/{job_id}",
    response_model=JobStatus,
    summary="Check job status",
    description="Get the current status and progress of a processing job.",
)
async def get_job_status(
    job_id: UUID,
    api_key: APIKey = Depends(get_api_key),
    db: AsyncSession = Depends(get_db),
) -> JobStatus:
    """
    Get the status of a processing job.

    Status values:
    - `queued`: Job is waiting to be processed
    - `processing`: Job is currently being processed
    - `completed`: Job finished successfully
    - `failed`: Job encountered an error

    Progress is a percentage (0-100) indicating how much of the job is complete.
    """
    job = await job_service.get_job(db, job_id, api_key_id=api_key.id)

    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {job_id} not found",
        )

    return JobStatus(
        job_id=job.id,
        status=job.status,
        progress=job.progress,
        stage=job.stage,
        created_at=job.created_at,
        started_at=job.started_at,
        estimated_completion=None,  # Could calculate based on average times
    )
