"""
Prometheus metrics middleware for API observability.
"""

import sys

# prometheus-fastapi-instrumentator requires Python 3.9+
# Handle gracefully for older Python versions
_METRICS_AVAILABLE = sys.version_info >= (3, 9)

if _METRICS_AVAILABLE:
    try:
        from prometheus_client import Counter, Gauge, Histogram
        from prometheus_fastapi_instrumentator import Instrumentator, metrics
    except ImportError:
        _METRICS_AVAILABLE = False

if not _METRICS_AVAILABLE:
    # Provide stub implementations for older Python or missing dependencies
    class _StubMetric:
        def __init__(self, *args, **kwargs):
            pass
        def labels(self, **kwargs):
            return self
        def inc(self, *args):
            pass
        def dec(self, *args):
            pass
        def observe(self, *args):
            pass

    Counter = Gauge = Histogram = _StubMetric

# Custom metrics for job processing
JOBS_CREATED = Counter(
    "callscore_jobs_created_total",
    "Total number of jobs created",
    ["status"],
)

JOBS_COMPLETED = Counter(
    "callscore_jobs_completed_total",
    "Total number of jobs completed",
    ["status"],  # completed, failed
)

JOB_PROCESSING_DURATION = Histogram(
    "callscore_job_processing_seconds",
    "Job processing duration in seconds",
    buckets=[10, 30, 60, 120, 300, 600, 900, 1200],
)

ACTIVE_JOBS = Gauge(
    "callscore_active_jobs",
    "Number of jobs currently being processed",
)

RATE_LIMIT_HITS = Counter(
    "callscore_rate_limit_hits_total",
    "Total number of rate limit rejections",
    ["endpoint"],
)

FILE_UPLOAD_SIZE = Histogram(
    "callscore_file_upload_bytes",
    "File upload sizes in bytes",
    buckets=[1e6, 5e6, 10e6, 50e6, 100e6, 250e6, 500e6],  # 1MB to 500MB
)

API_KEY_VALIDATIONS = Counter(
    "callscore_api_key_validations_total",
    "Total API key validation attempts",
    ["result"],  # valid, invalid, expired
)


def create_instrumentator():
    """
    Create and configure the Prometheus instrumentator.

    Returns:
        Configured Instrumentator instance or None if not available
    """
    if not _METRICS_AVAILABLE:
        return None

    instrumentator = Instrumentator(
        should_group_status_codes=True,
        should_ignore_untemplated=True,
        should_respect_env_var=True,
        should_instrument_requests_inprogress=True,
        excluded_handlers=["/metrics", "/health"],
        env_var_name="ENABLE_METRICS",
        inprogress_name="callscore_requests_inprogress",
        inprogress_labels=True,
    )

    # Add default metrics
    instrumentator.add(
        metrics.default(
            metric_namespace="callscore",
            metric_subsystem="api",
            should_include_handler=True,
            should_include_method=True,
            should_include_status=True,
            latency_highr_buckets=(0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0),
        )
    )

    # Add request size metric
    instrumentator.add(
        metrics.request_size(
            metric_namespace="callscore",
            metric_subsystem="api",
            should_include_handler=True,
            should_include_method=True,
        )
    )

    # Add response size metric
    instrumentator.add(
        metrics.response_size(
            metric_namespace="callscore",
            metric_subsystem="api",
            should_include_handler=True,
            should_include_method=True,
        )
    )

    return instrumentator


# Helper functions for recording custom metrics
def record_job_created(status: str = "queued"):
    """Record a job creation."""
    JOBS_CREATED.labels(status=status).inc()


def record_job_completed(status: str, duration_seconds: float = None):
    """Record a job completion."""
    JOBS_COMPLETED.labels(status=status).inc()
    if duration_seconds is not None:
        JOB_PROCESSING_DURATION.observe(duration_seconds)


def record_active_job_started():
    """Increment active jobs counter."""
    ACTIVE_JOBS.inc()


def record_active_job_finished():
    """Decrement active jobs counter."""
    ACTIVE_JOBS.dec()


def record_rate_limit_hit(endpoint: str):
    """Record a rate limit hit."""
    RATE_LIMIT_HITS.labels(endpoint=endpoint).inc()


def record_file_upload(size_bytes: int):
    """Record a file upload size."""
    FILE_UPLOAD_SIZE.observe(size_bytes)


def record_api_key_validation(result: str):
    """Record an API key validation attempt."""
    API_KEY_VALIDATIONS.labels(result=result).inc()
