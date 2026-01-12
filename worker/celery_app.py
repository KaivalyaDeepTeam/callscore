"""
Celery application configuration.
"""

# Load .env file before anything else
from dotenv import load_dotenv
load_dotenv()

from celery import Celery

from api.config import get_settings

settings = get_settings()

# Create Celery application
celery_app = Celery(
    "sales_audit_worker",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["worker.tasks"],
)

# Celery configuration
celery_app.conf.update(
    # Task settings
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    # Task execution
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_time_limit=1200,  # 20 minutes hard limit
    task_soft_time_limit=900,  # 15 minutes soft limit
    # Worker settings
    worker_prefetch_multiplier=1,  # One task at a time per worker
    worker_concurrency=1,  # Single thread (GPU tasks)
    worker_pool="solo",  # Use solo pool for CUDA compatibility (no forking)
    # Result settings
    result_expires=86400,  # 24 hours
    # Retry settings
    task_default_retry_delay=60,
    task_max_retries=2,
    # Queue settings
    task_default_queue="audio_processing",
    task_queues={
        "audio_processing": {
            "exchange": "audio_processing",
            "routing_key": "audio.process",
        },
    },
    task_routes={
        "worker.tasks.process_audio_task": {"queue": "audio_processing"},
    },
)
