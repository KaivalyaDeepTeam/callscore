"""
Job results endpoint.
"""

from __future__ import annotations

from typing import Union
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.database import get_db
from api.db.models import APIKey
from api.dependencies import get_api_key
from api.schemas.job import (
    AuditResult,
    DispositionVerification,
    JobError,
    JobResult,
    ProcessingMetadata,
    QualityResult,
    RAZTResult,
    RAZTViolation,
    TranscriptionResult,
)
from api.services.job_service import job_service

router = APIRouter(prefix="/result", tags=["Results"])


@router.get(
    "/{job_id}",
    response_model=Union[JobResult, JobError],
    summary="Get job results",
    description="Retrieve the results of a completed processing job.",
)
async def get_job_result(
    job_id: UUID,
    api_key: APIKey = Depends(get_api_key),
    db: AsyncSession = Depends(get_db),
) -> Union[JobResult, JobError]:
    """
    Get the results of a completed job.

    Returns:
    - **transcription**: Merged transcript with speaker labels, plus raw outputs
    - **audit**: RAZT compliance check and quality scorecard (if audit was enabled)
    - **metadata**: Processing information
    """
    job = await job_service.get_job(db, job_id, api_key_id=api_key.id)

    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {job_id} not found",
        )

    if job.status == "failed":
        return JobError(
            job_id=job.id,
            status="failed",
            error_message=job.error_message or "Unknown error",
            created_at=job.created_at,
            failed_at=job.completed_at,
        )

    if job.status != "completed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Job is not complete. Current status: {job.status}",
        )

    result = job.result or {}

    # Build transcription result
    transcription_data = result.get("transcription", {})
    transcription = TranscriptionResult(
        merged_transcript=transcription_data.get("merged_transcript", ""),
        audio_duration_seconds=transcription_data.get("audio_duration_seconds"),
    )

    # Build audit result if present
    audit = None
    audit_data = result.get("audit")
    if audit_data:
        razt_data = audit_data.get("razt", {})
        quality_data = audit_data.get("quality", {})
        disposition_data = audit_data.get("disposition_verification")

        razt = RAZTResult(
            has_zt_violation=razt_data.get("has_zt_violation", False),
            has_ra_violation=razt_data.get("has_ra_violation", False),
            violations=[
                RAZTViolation(**v) for v in razt_data.get("violations", [])
            ],
            summary=razt_data.get("summary", ""),
        )

        quality = QualityResult(
            total_score=quality_data.get("total_score", 0),
            grade=quality_data.get("grade", "F"),
            parameters=quality_data.get("parameters", []),
            strengths=quality_data.get("strengths", []),
            improvements=quality_data.get("improvements", []),
        )

        disposition_verification = None
        if disposition_data:
            disposition_verification = DispositionVerification(
                marked=disposition_data.get("marked"),
                actual=disposition_data.get("actual"),
                correct=disposition_data.get("correct", False),
                score=disposition_data.get("score", 0),
            )

        audit = AuditResult(
            razt=razt,
            quality=quality,
            overall_recommendation=audit_data.get("overall_recommendation", "Unknown"),
            disposition_verification=disposition_verification,
        )

    # Build metadata
    metadata_result = result.get("metadata", {})
    processing_metadata = ProcessingMetadata(
        audio_file=job.original_filename,
        file_size_bytes=job.file_size_bytes,
        preprocessing_applied=metadata_result.get("preprocessing_applied", False),
        diarization_applied=metadata_result.get("diarization_applied", False),
        speaker_count=metadata_result.get("speaker_count", 0),
    )

    return JobResult(
        job_id=job.id,
        status=job.status,
        created_at=job.created_at,
        completed_at=job.completed_at,
        processing_time_seconds=job.processing_time_seconds,
        transcription=transcription,
        audit=audit,
        metadata=processing_metadata,
    )
