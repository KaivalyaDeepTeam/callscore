"""
Tests for custom exceptions.
"""

import pytest

from api.exceptions import (
    CallScoreError,
    TranscriptionError,
    ModelLoadError,
    ModelNotFoundError,
    AudioLoadError,
    AudioProcessingError,
    InferenceError,
    DiarizationError,
    APIError,
    RateLimitError,
    AuthenticationError,
    AuthorizationError,
    ValidationError,
    ExternalServiceError,
    OpenAIError,
    OpenAIRateLimitError,
    OpenAITimeoutError,
    CircuitBreakerOpenError,
    RedisError,
    ProcessingError,
    JobNotFoundError,
    JobAlreadyExistsError,
    GPUResourceError,
    ProcessingTimeoutError,
    AuditError,
    AuditParseError,
    MergeError,
)


class TestCallScoreError:
    """Tests for base CallScoreError."""

    def test_basic_error(self):
        """Test basic error creation."""
        error = CallScoreError("Something went wrong")
        assert str(error) == "Something went wrong"
        assert error.message == "Something went wrong"
        assert error.error_code == "CALLSCORE_ERROR"
        assert error.details == {}

    def test_error_with_code_and_details(self):
        """Test error with custom code and details."""
        error = CallScoreError(
            "Custom error",
            error_code="CUSTOM_ERROR",
            details={"key": "value"}
        )
        assert error.error_code == "CUSTOM_ERROR"
        assert error.details == {"key": "value"}

    def test_to_dict(self):
        """Test error serialization."""
        error = CallScoreError(
            "Test error",
            error_code="TEST",
            details={"foo": "bar"}
        )
        result = error.to_dict()
        assert result == {
            "error": "TEST",
            "message": "Test error",
            "details": {"foo": "bar"}
        }


class TestTranscriptionErrors:
    """Tests for transcription-related errors."""

    def test_model_load_error(self):
        """Test ModelLoadError creation."""
        error = ModelLoadError("whisper-large-v3", "Out of memory")
        assert "whisper-large-v3" in str(error)
        assert "Out of memory" in str(error)
        assert error.error_code == "MODEL_LOAD_ERROR"
        assert error.details["model_name"] == "whisper-large-v3"
        assert error.details["reason"] == "Out of memory"

    def test_model_not_found_error(self):
        """Test ModelNotFoundError creation."""
        error = ModelNotFoundError("/models/whisper")
        assert "/models/whisper" in str(error)
        assert error.error_code == "MODEL_NOT_FOUND"
        assert error.details["model_path"] == "/models/whisper"

    def test_audio_load_error(self):
        """Test AudioLoadError creation."""
        error = AudioLoadError("/audio/test.wav", "File corrupted")
        assert "/audio/test.wav" in str(error)
        assert "File corrupted" in str(error)
        assert error.error_code == "AUDIO_LOAD_ERROR"

    def test_audio_processing_error(self):
        """Test AudioProcessingError creation."""
        error = AudioProcessingError("noise_reduction", "Invalid input")
        assert "noise_reduction" in str(error)
        assert error.error_code == "AUDIO_PROCESSING_ERROR"
        assert error.details["stage"] == "noise_reduction"

    def test_inference_error(self):
        """Test InferenceError creation."""
        error = InferenceError("whisper-v3", "CUDA out of memory")
        assert "whisper-v3" in str(error)
        assert error.error_code == "INFERENCE_ERROR"

    def test_diarization_error(self):
        """Test DiarizationError creation."""
        error = DiarizationError("No speakers detected")
        assert "No speakers detected" in str(error)
        assert error.error_code == "DIARIZATION_ERROR"


class TestAPIErrors:
    """Tests for API-related errors."""

    def test_rate_limit_error(self):
        """Test RateLimitError creation."""
        error = RateLimitError(retry_after=30)
        assert "30" in str(error)
        assert error.error_code == "RATE_LIMIT_EXCEEDED"
        assert error.retry_after == 30
        assert error.details["retry_after"] == 30

    def test_authentication_error(self):
        """Test AuthenticationError creation."""
        error = AuthenticationError()
        assert "API key" in str(error)
        assert error.error_code == "AUTHENTICATION_ERROR"

    def test_authentication_error_custom_reason(self):
        """Test AuthenticationError with custom reason."""
        error = AuthenticationError("Token expired")
        assert "Token expired" in str(error)

    def test_authorization_error(self):
        """Test AuthorizationError creation."""
        error = AuthorizationError()
        assert "permission" in str(error).lower()
        assert error.error_code == "AUTHORIZATION_ERROR"

    def test_validation_error(self):
        """Test ValidationError creation."""
        error = ValidationError("file_size", "Must be less than 500MB")
        assert "file_size" in str(error)
        assert error.error_code == "VALIDATION_ERROR"
        assert error.details["field"] == "file_size"


class TestExternalServiceErrors:
    """Tests for external service errors."""

    def test_openai_error(self):
        """Test OpenAIError creation."""
        error = OpenAIError("Invalid API key", status_code=401)
        assert "Invalid API key" in str(error)
        assert error.error_code == "OPENAI_ERROR"
        assert error.status_code == 401
        assert error.service == "openai"

    def test_openai_rate_limit_error(self):
        """Test OpenAIRateLimitError creation."""
        error = OpenAIRateLimitError(retry_after=60)
        assert error.error_code == "OPENAI_RATE_LIMIT"
        assert error.status_code == 429
        assert error.retry_after == 60

    def test_openai_timeout_error(self):
        """Test OpenAITimeoutError creation."""
        error = OpenAITimeoutError(timeout_seconds=30.0)
        assert "30" in str(error)
        assert error.error_code == "OPENAI_TIMEOUT"
        assert error.status_code == 408

    def test_circuit_breaker_open_error(self):
        """Test CircuitBreakerOpenError creation."""
        error = CircuitBreakerOpenError("openai", reset_time=45.5)
        assert "openai" in str(error)
        assert "45.5" in str(error)
        assert error.error_code == "CIRCUIT_BREAKER_OPEN"
        assert error.reset_time == 45.5

    def test_redis_error(self):
        """Test RedisError creation."""
        error = RedisError("SET", "Connection refused")
        assert "SET" in str(error)
        assert "Connection refused" in str(error)
        assert error.error_code == "REDIS_ERROR"
        assert error.details["operation"] == "SET"


class TestProcessingErrors:
    """Tests for processing errors."""

    def test_job_not_found_error(self):
        """Test JobNotFoundError creation."""
        error = JobNotFoundError("abc-123")
        assert "abc-123" in str(error)
        assert error.error_code == "JOB_NOT_FOUND"
        assert error.details["job_id"] == "abc-123"

    def test_job_already_exists_error(self):
        """Test JobAlreadyExistsError creation."""
        error = JobAlreadyExistsError("abc-123")
        assert "abc-123" in str(error)
        assert error.error_code == "JOB_ALREADY_EXISTS"

    def test_gpu_resource_error(self):
        """Test GPUResourceError creation."""
        error = GPUResourceError("No GPU available", timeout=300.0)
        assert "No GPU available" in str(error)
        assert error.error_code == "GPU_RESOURCE_ERROR"
        assert error.details["timeout"] == 300.0

    def test_processing_timeout_error(self):
        """Test ProcessingTimeoutError creation."""
        error = ProcessingTimeoutError("job-123", timeout_seconds=900.0)
        assert "job-123" in str(error)
        assert "900" in str(error)
        assert error.error_code == "PROCESSING_TIMEOUT"


class TestAuditErrors:
    """Tests for audit errors."""

    def test_audit_parse_error(self):
        """Test AuditParseError creation."""
        error = AuditParseError("Invalid JSON", raw_response='{"broken')
        assert "Invalid JSON" in str(error)
        assert error.error_code == "AUDIT_PARSE_ERROR"
        assert "raw_response_preview" in error.details

    def test_audit_parse_error_truncates_response(self):
        """Test that raw response is truncated."""
        long_response = "x" * 1000
        error = AuditParseError("Error", raw_response=long_response)
        assert len(error.details["raw_response_preview"]) == 500

    def test_merge_error(self):
        """Test MergeError creation."""
        error = MergeError("Transcripts incompatible")
        assert "Transcripts incompatible" in str(error)
        assert error.error_code == "MERGE_ERROR"


class TestExceptionInheritance:
    """Tests for exception inheritance hierarchy."""

    def test_transcription_error_is_callscore_error(self):
        """TranscriptionError inherits from CallScoreError."""
        error = TranscriptionError("Test")
        assert isinstance(error, CallScoreError)
        assert isinstance(error, Exception)

    def test_api_error_is_callscore_error(self):
        """APIError inherits from CallScoreError."""
        error = APIError("Test")
        assert isinstance(error, CallScoreError)

    def test_model_load_error_is_transcription_error(self):
        """ModelLoadError inherits from TranscriptionError."""
        error = ModelLoadError("model", "reason")
        assert isinstance(error, TranscriptionError)
        assert isinstance(error, CallScoreError)

    def test_openai_error_is_external_service_error(self):
        """OpenAIError inherits from ExternalServiceError."""
        error = OpenAIError("Test")
        assert isinstance(error, ExternalServiceError)
        assert isinstance(error, CallScoreError)

    def test_can_catch_by_base_type(self):
        """Can catch specific errors by base type."""
        errors = [
            ModelLoadError("m", "r"),
            AudioLoadError("a", "r"),
            InferenceError("m", "r"),
        ]

        for error in errors:
            try:
                raise error
            except TranscriptionError as e:
                # Should be caught
                assert isinstance(e, TranscriptionError)
