"""
SQLAlchemy ORM models for Jobs and API Keys.
"""

import uuid
from datetime import datetime, timezone
from typing import Optional


def utcnow() -> datetime:
    """Return current UTC time with timezone info."""
    return datetime.now(timezone.utc)

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    TypeDecorator,
)
from sqlalchemy.dialects.postgresql import JSONB as PostgresJSONB, UUID
from sqlalchemy.orm import relationship

from api.db.database import Base


class JSONType(TypeDecorator):
    """
    A JSON type that uses JSONB for PostgreSQL and JSON for other databases.
    This allows tests to run with SQLite while production uses PostgreSQL JSONB.
    """
    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(PostgresJSONB())
        return dialect.type_descriptor(JSON())


class APIKey(Base):
    """API Key model for authentication."""

    __tablename__ = "api_keys"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    key_hash = Column(String(64), unique=True, nullable=False, index=True)
    key_prefix = Column(String(16), nullable=False)
    name = Column(String(100), nullable=True)

    # Status
    is_active = Column(Boolean, default=True, index=True)

    # Rate limits
    rate_limit_per_minute = Column(Integer, default=10)
    rate_limit_per_day = Column(Integer, default=1000)

    # Usage tracking
    total_requests = Column(Integer, default=0)
    last_used_at = Column(DateTime(timezone=True), nullable=True)

    # Metadata
    created_at = Column(DateTime(timezone=True), default=utcnow)
    created_by = Column(String(100), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=True)

    # Relationships
    jobs = relationship("Job", back_populates="api_key")

    __table_args__ = (
        Index("idx_api_keys_active_hash", "is_active", "key_hash"),
    )


class Job(Base):
    """Job model for tracking audio processing tasks."""

    __tablename__ = "jobs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    api_key_id = Column(UUID(as_uuid=True), ForeignKey("api_keys.id"), nullable=False)

    # Status tracking
    status = Column(String(20), default="queued", nullable=False, index=True)
    progress = Column(Integer, default=0)
    stage = Column(String(50), nullable=True)

    # File info
    original_filename = Column(String(255), nullable=True)
    file_path = Column(String(500), nullable=True)
    file_size_bytes = Column(Integer, nullable=True)
    audio_duration_seconds = Column(Float, nullable=True)

    # Processing options (stored as JSON)
    options = Column(JSONType, default=dict)

    # Call metadata (stored as JSON)
    call_metadata = Column(JSONType, default=dict)

    # Results (stored as JSON)
    result = Column(JSONType, nullable=True)
    error_message = Column(Text, nullable=True)

    # Timestamps
    created_at = Column(DateTime(timezone=True), default=utcnow, index=True)
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=True)

    # Worker info
    worker_id = Column(String(100), nullable=True)
    celery_task_id = Column(String(100), nullable=True)

    # Processing time
    processing_time_seconds = Column(Float, nullable=True)

    # Relationships
    api_key = relationship("APIKey", back_populates="jobs")

    __table_args__ = (
        Index("idx_jobs_api_key_status", "api_key_id", "status"),
        Index("idx_jobs_created_at", "created_at"),
    )

    @property
    def is_terminal(self) -> bool:
        """Check if job is in a terminal state."""
        return self.status in ("completed", "failed")
