"""
Audio processing endpoint.
"""

import json
import logging
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.database import get_db
from api.db.models import APIKey
from api.dependencies import get_api_key
from api.middleware.metrics import record_file_upload, record_job_created
from api.schemas.job import CallMetadata, JobSubmitted, ProcessingOptions
from api.services.job_service import job_service
from api.services.storage_service import storage_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/process", tags=["Processing"])


@router.post(
    "",
    response_model=JobSubmitted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit audio for processing",
    description="Upload an audio file for transcription and optional audit.",
)
async def process_audio(
    file: UploadFile = File(..., description="Audio file (WAV, MP3, M4A, etc.)"),
    options: str = Form(
        "{}",
        description="Processing options as JSON string",
    ),
    metadata: str = Form(
        "{}",
        description="Call metadata as JSON string",
    ),
    api_key: APIKey = Depends(get_api_key),
    db: AsyncSession = Depends(get_db),
) -> JobSubmitted:
    """
    Submit an audio file for processing.

    The file will be queued for:
    1. Dual transcription (Whisper V3 + Hindi2Hinglish)
    2. Transcript merging (GPT-powered)
    3. RAZT compliance audit (optional)
    4. Quality scoring (optional)

    Returns a job_id to track progress.
    """
    # Validate file
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename provided",
        )

    if not storage_service.validate_file_extension(file.filename):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format. Allowed: {', '.join(storage_service.ALLOWED_EXTENSIONS)}",
        )

    # Parse options
    try:
        options_dict = json.loads(options) if options else {}
        processing_options = ProcessingOptions(**options_dict)
    except (json.JSONDecodeError, ValueError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid options format: {str(e)}",
        )

    # Parse metadata
    try:
        metadata_dict = json.loads(metadata) if metadata else {}
        if metadata_dict:
            CallMetadata(**metadata_dict)  # Validate
    except (json.JSONDecodeError, ValueError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid metadata format: {str(e)}",
        )

    # Generate job ID
    job_id = uuid.uuid4()

    # Save uploaded file
    try:
        file_path, file_size = await storage_service.save_upload_async(
            file.file,
            file.filename,
            job_id,
        )
        # Record file upload metric
        record_file_upload(file_size)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )

    # Create job record
    job = await job_service.create_job(
        db=db,
        api_key_id=api_key.id,
        original_filename=file.filename,
        file_path=file_path,
        file_size_bytes=file_size,
        options=processing_options.model_dump(),
        metadata=metadata_dict,
    )

    # Record job creation metric
    record_job_created("queued")

    # Queue Celery task
    try:
        from worker.tasks import process_audio_task

        task = process_audio_task.delay(
            job_id=str(job.id),
            file_path=file_path,
            options=processing_options.model_dump(),
            metadata=metadata_dict,
        )

        # Store Celery task ID
        await job_service.set_celery_task_id(db, job.id, task.id)
        logger.info(
            "Job queued for processing",
            extra={
                "job_id": str(job.id),
                "celery_task_id": task.id,
                "file_size_bytes": file_size,
            }
        )

    except Exception as e:
        # If Celery fails, still return the job but log the error
        logger.error(
            "Failed to queue Celery task",
            extra={"job_id": str(job.id), "error": str(e)},
            exc_info=True,
        )

    return JobSubmitted(
        job_id=job.id,
        status="queued",
        created_at=job.created_at,
        message="Job queued for processing",
    )
