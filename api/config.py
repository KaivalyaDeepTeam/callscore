"""
API Configuration using Pydantic Settings.
Loads from environment variables with .env file support.
"""

from functools import lru_cache
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # API Settings
    api_title: str = "Sales AI Assistant API"
    api_version: str = "1.0.0"
    api_description: str = "Audio transcription and sales call audit API"
    debug: bool = False

    # Server Settings
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4

    # Database
    database_url: str = "postgresql+asyncpg://user:pass@localhost:5432/sales_audit"
    database_pool_size: int = 20
    database_max_overflow: int = 10

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Celery
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # OpenAI
    openai_api_key: str = ""

    # HuggingFace (for pyannote diarization)
    hf_token: Optional[str] = None

    # File Storage
    upload_dir: str = "./uploads"
    max_file_size_mb: int = 500
    file_retention_hours: int = 24

    # Models
    models_dir: str = "./models"

    # Processing Defaults
    default_audit_model: str = "o1"
    default_merge_model: str = "gpt-4o-2024-11-20"

    # Rate Limiting
    rate_limit_per_minute: int = 10
    rate_limit_per_day: int = 1000

    # Security
    api_key_prefix: str = "sk-sales-"
    cors_origins: str = ""  # Comma-separated list of allowed origins, empty = allow all in debug mode only


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
