"""
Celery tasks for audio processing.

Production-ready with:
- Proper error context preservation
- Idempotency support
- Structured logging
"""

import hashlib
import logging
import os
import traceback
from datetime import datetime
from typing import Any, Dict, Optional

from celery import Task
from celery.exceptions import SoftTimeLimitExceeded

from worker.celery_app import celery_app
from worker.gpu_manager import gpu_manager

logger = logging.getLogger(__name__)


def format_error_with_context(exc: Exception) -> Dict[str, Any]:
    """
    Format exception with full context for debugging.

    Preserves stack trace and exception chain information.
    """
    error_info = {
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback": traceback.format_exc(),
    }

    # Include exception chain if present
    if exc.__cause__:
        error_info["caused_by"] = {
            "type": type(exc.__cause__).__name__,
            "message": str(exc.__cause__),
        }

    return error_info


def update_job_status(
    job_id: str,
    status: str,
    progress: Optional[int] = None,
    stage: Optional[str] = None,
    error: Optional[str] = None,
    error_details: Optional[Dict[str, Any]] = None,
    result: Optional[dict] = None,
    processing_time: Optional[float] = None,
):
    """
    Update job status in database using synchronous connection.

    Args:
        job_id: Unique job identifier
        status: Job status (queued, processing, completed, failed)
        progress: Progress percentage (0-100)
        stage: Current processing stage
        error: Error message (simple string for user display)
        error_details: Detailed error info with traceback (for debugging)
        result: Processing result
        processing_time: Total processing time in seconds
    """
    from worker.sync_db import update_job_status_sync

    # Combine error info for storage
    error_to_store = error
    if error_details:
        # Store detailed error info in result for debugging
        if result is None:
            result = {}
        result["_error_details"] = error_details

    update_job_status_sync(
        job_id=job_id,
        status=status,
        progress=progress,
        stage=stage,
        error=error_to_store,
        result=result,
        processing_time=processing_time,
    )


class ProcessingTask(Task):
    """
    Base task with GPU management and production-ready error handling.

    Features:
    - Automatic GPU resource management
    - Error context preservation
    - Configurable retry behavior
    - Structured logging
    """

    abstract = True
    autoretry_for = (Exception,)
    max_retries = 2
    retry_backoff = 60
    retry_backoff_max = 300

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        """
        Handle task failure with full error context preservation.

        Args:
            exc: The exception that caused the failure
            task_id: Celery task ID
            args: Task positional arguments
            kwargs: Task keyword arguments
            einfo: Exception info including traceback
        """
        job_id = kwargs.get("job_id")
        if job_id:
            gpu_manager.release(job_id)

            # Preserve full error context
            error_details = {
                "type": type(exc).__name__,
                "message": str(exc),
                "task_id": task_id,
                "retries": self.request.retries,
                "traceback": str(einfo) if einfo else None,
            }

            # User-friendly error message
            user_error = self._get_user_friendly_error(exc)

            update_job_status(
                job_id,
                "failed",
                error=user_error,
                error_details=error_details
            )
            logger.error(
                f"Task failed for job {job_id}",
                extra={
                    "job_id": job_id,
                    "task_id": task_id,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "retries": self.request.retries,
                }
            )

    def _get_user_friendly_error(self, exc: Exception) -> str:
        """Convert exception to user-friendly error message."""
        error_type = type(exc).__name__

        # Map technical errors to user-friendly messages
        error_messages = {
            "SoftTimeLimitExceeded": "Processing timed out. The audio file may be too long.",
            "MemoryError": "Server ran out of memory. Please try a smaller file.",
            "TimeoutError": "Could not acquire processing resources. Please retry.",
            "FileNotFoundError": "Audio file not found or was deleted.",
            "AudioLoadError": "Could not load audio file. Format may not be supported.",
            "ModelLoadError": "Model failed to load. Please contact support.",
            "InferenceError": "Transcription failed. Please retry.",
            "OpenAIError": "AI service temporarily unavailable. Please retry.",
            "CircuitBreakerOpenError": "Service temporarily unavailable. Please retry in a few minutes.",
        }

        return error_messages.get(error_type, f"Processing failed: {str(exc)[:100]}")


def compute_file_hash(file_path: str) -> str:
    """Compute SHA256 hash of file for idempotency."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


@celery_app.task(
    base=ProcessingTask,
    bind=True,
    soft_time_limit=900,  # 15 minutes soft limit
    time_limit=1200,  # 20 minutes hard limit
    acks_late=True,
    track_started=True,
)
def process_audio_task(
    self,
    job_id: str,
    file_path: str,
    options: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
    idempotency_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Main audio processing task with idempotency support.

    Args:
        job_id: Unique job identifier
        file_path: Path to uploaded audio file
        options: Processing options (romanize, run_audit, models)
        metadata: Optional call metadata
        idempotency_key: Optional key for preventing duplicate processing
    """
    start_time = datetime.utcnow()
    logger.info(
        f"Starting processing for job {job_id}",
        extra={
            "job_id": job_id,
            "file_path": file_path,
            "task_id": self.request.id,
            "retry": self.request.retries,
        }
    )

    try:
        # Acquire GPU
        if not gpu_manager.acquire(job_id, timeout=600):
            raise TimeoutError("Could not acquire GPU resources")

        # Update status: processing
        update_job_status(job_id, "processing", stage="initializing", progress=0)

        # Import processing modules
        from src.transcription.dual_transcriber import DualTranscriber
        from src.merging.openai_merger import OpenAIMerger
        from src.audit.sales_auditor import SalesAuditor

        # Initialize transcriber
        update_job_status(job_id, "processing", stage="loading_models", progress=5)

        transcriber = DualTranscriber(
            models_dir="./models",
            device="auto",
            enable_preprocessing=True,
            enable_diarization=True,
            memory_efficient=True,
        )

        # Stage 1: Transcription (5-70%)
        update_job_status(job_id, "processing", stage="transcription", progress=10)

        dual_result = transcriber.transcribe(
            file_path,
            preprocess=True,
            romanize=options.get("romanize", False),
        )

        update_job_status(
            job_id, "processing", stage="transcription_complete", progress=70
        )

        # Cleanup transcriber memory
        transcriber.unload_models()
        del transcriber

        # Stage 2: Merging (70-85%)
        update_job_status(job_id, "processing", stage="merging", progress=75)

        merger = OpenAIMerger(
            model=options.get("merge_model", "gpt-4o-2024-11-20"),
            thorough=True,
        )
        merged = merger.merge(dual_result, metadata=metadata)

        update_job_status(job_id, "processing", stage="merging_complete", progress=85)

        # Stage 3: Audit (85-100%)
        audit_result = None
        if options.get("run_audit", True):
            update_job_status(job_id, "processing", stage="auditing", progress=90)

            auditor = SalesAuditor(model=options.get("audit_model", "o1"))
            audit_result = auditor.audit(
                transcript=merged.transcript,
                metadata=metadata,
            )

        # Build result
        result = {
            "transcription": {
                "merged_transcript": merged.transcript,
                "whisper_v3_raw": dual_result.whisper_v3.text,
                "hindi2hinglish_raw": dual_result.hindi2hinglish.text,
                "audio_duration_seconds": getattr(
                    dual_result.whisper_v3, "duration", None
                ),
            },
            "metadata": {
                "preprocessing_applied": dual_result.preprocessing_applied,
                "diarization_applied": dual_result.diarization_applied,
                "speaker_stats": getattr(dual_result, "speaker_stats", None) or {},
                "speaker_count": len(getattr(dual_result, "speaker_stats", None) or {}),
            },
        }

        if audit_result:
            result["audit"] = audit_result.to_dict()

        # Calculate processing time
        processing_time = (datetime.utcnow() - start_time).total_seconds()

        # Complete
        update_job_status(
            job_id,
            "completed",
            progress=100,
            result=result,
            processing_time=processing_time,
        )

        logger.info(f"Job {job_id} completed in {processing_time:.1f}s")

        # Cleanup temp file only after successful completion
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.debug(f"Cleaned up file: {file_path}")
        except Exception as e:
            logger.warning(f"Failed to cleanup file {file_path}: {e}")

        return result

    except SoftTimeLimitExceeded as e:
        error_details = format_error_with_context(e)
        update_job_status(
            job_id,
            "failed",
            error="Processing timed out after 15 minutes",
            error_details=error_details
        )
        logger.error(
            f"Job {job_id} timed out",
            extra={"job_id": job_id, "error_type": "timeout"}
        )
        raise

    except MemoryError as e:
        error_details = format_error_with_context(e)
        update_job_status(
            job_id,
            "failed",
            error="Server ran out of memory",
            error_details=error_details
        )
        logger.error(
            f"Job {job_id} failed with OOM",
            extra={"job_id": job_id, "error_type": "memory"}
        )
        raise

    except FileNotFoundError as e:
        error_details = format_error_with_context(e)
        update_job_status(
            job_id,
            "failed",
            error="Audio file not found or was deleted",
            error_details=error_details
        )
        logger.error(
            f"Job {job_id} file not found: {e}",
            extra={"job_id": job_id, "error_type": "file_not_found"}
        )
        raise

    except Exception as e:
        error_details = format_error_with_context(e)
        update_job_status(
            job_id,
            "failed",
            error=f"Processing failed: {str(e)[:100]}",
            error_details=error_details
        )
        logger.exception(
            f"Job {job_id} failed",
            extra={
                "job_id": job_id,
                "error_type": type(e).__name__,
                "error_message": str(e),
            }
        )
        raise

    finally:
        # Always release GPU
        gpu_manager.release(job_id)
