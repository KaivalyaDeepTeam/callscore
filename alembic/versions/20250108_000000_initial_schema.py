"""Initial schema - API Keys and Jobs tables

Revision ID: 001_initial
Revises:
Create Date: 2025-01-08 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Create api_keys table
    op.create_table(
        "api_keys",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("key_hash", sa.String(64), unique=True, nullable=False),
        sa.Column("key_prefix", sa.String(16), nullable=False),
        sa.Column("name", sa.String(100), nullable=True),
        sa.Column("is_active", sa.Boolean(), default=True),
        sa.Column("rate_limit_per_minute", sa.Integer(), default=10),
        sa.Column("rate_limit_per_day", sa.Integer(), default=1000),
        sa.Column("total_requests", sa.Integer(), default=0),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_by", sa.String(100), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
    )

    # Create indexes on api_keys
    op.create_index("ix_api_keys_key_hash", "api_keys", ["key_hash"])
    op.create_index("ix_api_keys_is_active", "api_keys", ["is_active"])
    op.create_index("idx_api_keys_active_hash", "api_keys", ["is_active", "key_hash"])

    # Create jobs table
    op.create_table(
        "jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "api_key_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("api_keys.id"),
            nullable=False,
        ),
        sa.Column("status", sa.String(20), default="queued", nullable=False),
        sa.Column("progress", sa.Integer(), default=0),
        sa.Column("stage", sa.String(50), nullable=True),
        sa.Column("original_filename", sa.String(255), nullable=True),
        sa.Column("file_path", sa.String(500), nullable=True),
        sa.Column("file_size_bytes", sa.Integer(), nullable=True),
        sa.Column("audio_duration_seconds", sa.Float(), nullable=True),
        sa.Column("options", postgresql.JSONB(), default=dict),
        sa.Column("call_metadata", postgresql.JSONB(), default=dict),
        sa.Column("result", postgresql.JSONB(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("worker_id", sa.String(100), nullable=True),
        sa.Column("celery_task_id", sa.String(100), nullable=True),
        sa.Column("processing_time_seconds", sa.Float(), nullable=True),
    )

    # Create indexes on jobs
    op.create_index("ix_jobs_status", "jobs", ["status"])
    op.create_index("idx_jobs_api_key_status", "jobs", ["api_key_id", "status"])
    op.create_index("idx_jobs_created_at", "jobs", ["created_at"])


def downgrade() -> None:
    # Drop indexes
    op.drop_index("idx_jobs_created_at", table_name="jobs")
    op.drop_index("idx_jobs_api_key_status", table_name="jobs")
    op.drop_index("ix_jobs_status", table_name="jobs")

    # Drop jobs table
    op.drop_table("jobs")

    # Drop api_keys indexes
    op.drop_index("idx_api_keys_active_hash", table_name="api_keys")
    op.drop_index("ix_api_keys_is_active", table_name="api_keys")
    op.drop_index("ix_api_keys_key_hash", table_name="api_keys")

    # Drop api_keys table
    op.drop_table("api_keys")
