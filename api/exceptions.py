"""
Custom exceptions for production-grade error handling.

Provides specific exception types for better debugging and error recovery.
"""

from typing import Optional, Dict, Any


class CallScoreError(Exception):
    """Base exception for all CallScore errors."""

    def __init__(
        self,
        message: str,
        error_code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code or "CALLSCORE_ERROR"
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error": self.error_code,
            "message": self.message,
            "details": self.details
        }


# === Transcription Errors ===

class TranscriptionError(CallScoreError):
    """Base exception for transcription errors."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "TRANSCRIPTION_ERROR", details)


class ModelLoadError(TranscriptionError):
    """Raised when a model fails to load."""

    def __init__(self, model_name: str, reason: str):
        super().__init__(
            f"Failed to load model '{model_name}': {reason}",
            {"model_name": model_name, "reason": reason}
        )
        self.error_code = "MODEL_LOAD_ERROR"


class ModelNotFoundError(TranscriptionError):
    """Raised when a model file is not found."""

    def __init__(self, model_path: str):
        super().__init__(
            f"Model not found at: {model_path}",
            {"model_path": model_path}
        )
        self.error_code = "MODEL_NOT_FOUND"


class AudioLoadError(TranscriptionError):
    """Raised when audio file cannot be loaded."""

    def __init__(self, audio_path: str, reason: str):
        super().__init__(
            f"Failed to load audio file '{audio_path}': {reason}",
            {"audio_path": audio_path, "reason": reason}
        )
        self.error_code = "AUDIO_LOAD_ERROR"


class AudioProcessingError(TranscriptionError):
    """Raised when audio preprocessing fails."""

    def __init__(self, stage: str, reason: str):
        super().__init__(
            f"Audio processing failed at '{stage}': {reason}",
            {"stage": stage, "reason": reason}
        )
        self.error_code = "AUDIO_PROCESSING_ERROR"


class InferenceError(TranscriptionError):
    """Raised when model inference fails."""

    def __init__(self, model_name: str, reason: str):
        super().__init__(
            f"Inference failed for model '{model_name}': {reason}",
            {"model_name": model_name, "reason": reason}
        )
        self.error_code = "INFERENCE_ERROR"


class DiarizationError(TranscriptionError):
    """Raised when speaker diarization fails."""

    def __init__(self, reason: str):
        super().__init__(
            f"Speaker diarization failed: {reason}",
            {"reason": reason}
        )
        self.error_code = "DIARIZATION_ERROR"


# === API Errors ===

class APIError(CallScoreError):
    """Base exception for API-related errors."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "API_ERROR", details)


class RateLimitError(APIError):
    """Raised when rate limit is exceeded."""

    def __init__(self, retry_after: int):
        super().__init__(
            f"Rate limit exceeded. Retry after {retry_after} seconds.",
            {"retry_after": retry_after}
        )
        self.error_code = "RATE_LIMIT_EXCEEDED"
        self.retry_after = retry_after


class AuthenticationError(APIError):
    """Raised when authentication fails."""

    def __init__(self, reason: str = "Invalid or missing API key"):
        super().__init__(reason)
        self.error_code = "AUTHENTICATION_ERROR"


class AuthorizationError(APIError):
    """Raised when authorization fails."""

    def __init__(self, reason: str = "Insufficient permissions"):
        super().__init__(reason)
        self.error_code = "AUTHORIZATION_ERROR"


class ValidationError(APIError):
    """Raised when request validation fails."""

    def __init__(self, field: str, reason: str):
        super().__init__(
            f"Validation failed for '{field}': {reason}",
            {"field": field, "reason": reason}
        )
        self.error_code = "VALIDATION_ERROR"


# === External Service Errors ===

class ExternalServiceError(CallScoreError):
    """Base exception for external service errors."""

    def __init__(self, service: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "EXTERNAL_SERVICE_ERROR", details or {})
        self.details["service"] = service
        self.service = service


class OpenAIError(ExternalServiceError):
    """Raised when OpenAI API call fails."""

    def __init__(self, reason: str, status_code: Optional[int] = None):
        super().__init__(
            "openai",
            f"OpenAI API error: {reason}",
            {"status_code": status_code} if status_code else None
        )
        self.error_code = "OPENAI_ERROR"
        self.status_code = status_code


class OpenAIRateLimitError(OpenAIError):
    """Raised when OpenAI rate limit is hit."""

    def __init__(self, retry_after: Optional[int] = None):
        super().__init__(
            "Rate limit exceeded",
            status_code=429
        )
        self.error_code = "OPENAI_RATE_LIMIT"
        self.retry_after = retry_after


class OpenAITimeoutError(OpenAIError):
    """Raised when OpenAI request times out."""

    def __init__(self, timeout_seconds: float):
        super().__init__(
            f"Request timed out after {timeout_seconds}s",
            status_code=408
        )
        self.error_code = "OPENAI_TIMEOUT"


class CircuitBreakerOpenError(ExternalServiceError):
    """Raised when circuit breaker is open."""

    def __init__(self, service: str, reset_time: float):
        super().__init__(
            service,
            f"Circuit breaker open for '{service}'. Reset in {reset_time:.1f}s",
            {"reset_time": reset_time}
        )
        self.error_code = "CIRCUIT_BREAKER_OPEN"
        self.reset_time = reset_time


class RedisError(ExternalServiceError):
    """Raised when Redis operation fails."""

    def __init__(self, operation: str, reason: str):
        super().__init__(
            "redis",
            f"Redis {operation} failed: {reason}",
            {"operation": operation}
        )
        self.error_code = "REDIS_ERROR"


# === Processing Errors ===

class ProcessingError(CallScoreError):
    """Base exception for processing errors."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "PROCESSING_ERROR", details)


class JobNotFoundError(ProcessingError):
    """Raised when a job is not found."""

    def __init__(self, job_id: str):
        super().__init__(
            f"Job not found: {job_id}",
            {"job_id": job_id}
        )
        self.error_code = "JOB_NOT_FOUND"


class JobAlreadyExistsError(ProcessingError):
    """Raised when trying to create a duplicate job."""

    def __init__(self, job_id: str):
        super().__init__(
            f"Job already exists: {job_id}",
            {"job_id": job_id}
        )
        self.error_code = "JOB_ALREADY_EXISTS"


class GPUResourceError(ProcessingError):
    """Raised when GPU resources cannot be acquired."""

    def __init__(self, reason: str, timeout: Optional[float] = None):
        details = {"reason": reason}
        if timeout:
            details["timeout"] = timeout
        super().__init__(
            f"GPU resource error: {reason}",
            details
        )
        self.error_code = "GPU_RESOURCE_ERROR"


class ProcessingTimeoutError(ProcessingError):
    """Raised when processing times out."""

    def __init__(self, job_id: str, timeout_seconds: float):
        super().__init__(
            f"Processing timed out for job {job_id} after {timeout_seconds}s",
            {"job_id": job_id, "timeout_seconds": timeout_seconds}
        )
        self.error_code = "PROCESSING_TIMEOUT"


# === Audit Errors ===

class AuditError(CallScoreError):
    """Base exception for audit errors."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message, "AUDIT_ERROR", details)


class AuditParseError(AuditError):
    """Raised when audit response parsing fails."""

    def __init__(self, reason: str, raw_response: Optional[str] = None):
        details = {"reason": reason}
        if raw_response:
            details["raw_response_preview"] = raw_response[:500]
        super().__init__(
            f"Failed to parse audit response: {reason}",
            details
        )
        self.error_code = "AUDIT_PARSE_ERROR"


class MergeError(AuditError):
    """Raised when transcript merging fails."""

    def __init__(self, reason: str):
        super().__init__(
            f"Transcript merge failed: {reason}",
            {"reason": reason}
        )
        self.error_code = "MERGE_ERROR"
