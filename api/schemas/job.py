"""
Pydantic schemas for job management.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class ProcessingOptions(BaseModel):
    """Options for audio processing."""

    romanize: bool = Field(False, description="Output in Roman script instead of Devanagari")
    run_audit: bool = Field(True, description="Run RAZT and quality audit")
    audit_model: str = Field("o1", description="Model for audit (o1, gpt-4o)")
    merge_model: str = Field("gpt-4o-2024-11-20", description="Model for transcript merging")


class CallMetadata(BaseModel):
    """Metadata about the sales call."""

    owner_email: Optional[str] = Field(None, description="Email of the assigned counselor")
    call_type: Optional[str] = Field(None, description="Call type (inbound/outbound)")
    disposition: Optional[str] = Field(None, description="Marked disposition")
    sub_disposition: Optional[str] = Field(None, description="Sub-disposition")
    call_start_time: Optional[datetime] = Field(None, description="When the call started")


class JobCreate(BaseModel):
    """Schema for creating a new processing job."""

    options: ProcessingOptions = Field(default_factory=ProcessingOptions)
    metadata: Optional[CallMetadata] = None


class JobSubmitted(BaseModel):
    """Response after submitting a job."""

    job_id: UUID
    status: str = "queued"
    created_at: datetime
    message: str = "Job queued for processing"


class JobStatus(BaseModel):
    """Schema for job status response."""

    job_id: UUID
    status: str = Field(..., description="queued | processing | completed | failed")
    progress: int = Field(..., ge=0, le=100, description="Progress percentage")
    stage: Optional[str] = Field(None, description="Current processing stage")
    created_at: datetime
    started_at: Optional[datetime]
    estimated_completion: Optional[datetime] = None

    class Config:
        from_attributes = True


class TranscriptionResult(BaseModel):
    """Transcription output."""

    merged_transcript: str = Field(..., description="Final merged transcript with speaker labels")
    audio_duration_seconds: Optional[float] = None


class RAZTViolation(BaseModel):
    """A single RAZT violation."""

    category: str = Field(..., description="ZT or RA")
    violation_type: str
    evidence: str
    severity: str
    explanation: str


class RAZTResult(BaseModel):
    """RAZT compliance audit result."""

    has_zt_violation: bool = False
    has_ra_violation: bool = False
    violations: List[RAZTViolation] = Field(default_factory=list)
    summary: str = ""


class QualityResult(BaseModel):
    """Quality scorecard result."""

    total_score: int = Field(..., ge=0, le=100)
    grade: str = Field(..., description="A, B, C, D, or F")
    parameters: List[Dict[str, Any]] = Field(default_factory=list)
    strengths: List[str] = Field(default_factory=list)
    improvements: List[str] = Field(default_factory=list)


class DispositionVerification(BaseModel):
    """Disposition verification result."""

    marked: Optional[str] = None
    actual: Optional[str] = None
    correct: bool = False
    score: int = 0


class AuditResult(BaseModel):
    """Full audit result."""

    razt: RAZTResult
    quality: QualityResult
    overall_recommendation: str = Field(..., description="Pass, Coaching Required, or Fail")
    disposition_verification: Optional[DispositionVerification] = None


class ProcessingMetadata(BaseModel):
    """Metadata about the processing."""

    audio_file: Optional[str] = None
    file_size_bytes: Optional[int] = None
    preprocessing_applied: bool = False
    diarization_applied: bool = False
    speaker_count: int = 0


class JobResult(BaseModel):
    """Complete job result."""

    job_id: UUID
    status: str
    created_at: datetime
    completed_at: Optional[datetime]
    processing_time_seconds: Optional[float]

    transcription: TranscriptionResult
    audit: Optional[AuditResult] = None
    metadata: ProcessingMetadata

    class Config:
        from_attributes = True


class JobError(BaseModel):
    """Job error response."""

    job_id: UUID
    status: str = "failed"
    error_message: str
    created_at: datetime
    failed_at: Optional[datetime]
