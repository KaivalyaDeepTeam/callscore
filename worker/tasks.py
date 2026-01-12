"""
Celery tasks for audio processing.
"""

import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, Optional

from celery import Task
from celery.exceptions import SoftTimeLimitExceeded

from worker.celery_app import celery_app
from worker.gpu_manager import gpu_manager

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)


def update_job_status(
    job_id: str,
    status: str,
    progress: Optional[int] = None,
    stage: Optional[str] = None,
    error: Optional[str] = None,
    result: Optional[dict] = None,
    processing_time: Optional[float] = None,
):
    """Update job status in database using synchronous connection."""
    from worker.sync_db import update_job_status_sync

    update_job_status_sync(
        job_id=job_id,
        status=status,
        progress=progress,
        stage=stage,
        error=error,
        result=result,
        processing_time=processing_time,
    )


class ProcessingTask(Task):
    """Base task with GPU management and error handling."""

    abstract = True
    autoretry_for = (Exception,)
    max_retries = 2
    retry_backoff = 60
    retry_backoff_max = 300

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        """Handle task failure."""
        job_id = kwargs.get("job_id")
        if job_id:
            gpu_manager.release(job_id)
            update_job_status(job_id, "failed", error=str(exc))
            logger.error(f"Task failed for job {job_id}: {exc}")


@celery_app.task(
    base=ProcessingTask,
    bind=True,
    soft_time_limit=900,  # 15 minutes soft limit
    time_limit=1200,  # 20 minutes hard limit
    acks_late=True,
)
def process_audio_task(
    self,
    job_id: str,
    file_path: str,
    options: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Main audio processing task.

    Args:
        job_id: Unique job identifier
        file_path: Path to uploaded audio file
        options: Processing options (romanize, run_audit, models)
        metadata: Optional call metadata
    """
    start_time = datetime.utcnow()
    logger.info(f"Starting processing for job {job_id}")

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

    except SoftTimeLimitExceeded:
        error_msg = "Processing timeout exceeded"
        update_job_status(job_id, "failed", error=error_msg)
        logger.error(f"Job {job_id} timed out")
        raise

    except Exception as e:
        error_msg = str(e)
        update_job_status(job_id, "failed", error=error_msg)
        logger.exception(f"Job {job_id} failed: {e}")
        raise

    finally:
        # Always release GPU
        gpu_manager.release(job_id)
