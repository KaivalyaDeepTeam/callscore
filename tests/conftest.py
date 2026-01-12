"""
Pytest configuration and fixtures for Sales AI Assistant tests.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import AsyncGenerator, Generator
from unittest.mock import MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

# Set test environment before importing app modules
os.environ["DEBUG"] = "true"
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
os.environ["REDIS_URL"] = "redis://localhost:6379/0"
os.environ["OPENAI_API_KEY"] = "test-key"

from api.db.database import Base, get_db
from api.db.models import APIKey, Job
from api.main import app
from api.services.auth_service import auth_service


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """Create an event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture
async def async_engine():
    """Create an async engine for testing."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(async_engine) -> AsyncGenerator[AsyncSession, None]:
    """Create a database session for testing."""
    async_session_maker = async_sessionmaker(
        async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    async with async_session_maker() as session:
        yield session


@pytest_asyncio.fixture
async def client(async_engine) -> AsyncGenerator[AsyncClient, None]:
    """Create an async HTTP client for testing the API."""
    # Create session maker for this test
    async_session_maker = async_sessionmaker(
        async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    # Override the get_db dependency
    async def override_get_db():
        async with async_session_maker() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db

    # Mock Redis service for rate limiting
    with patch("api.services.redis_service.get_redis_service") as mock_redis:
        mock_service = MagicMock()
        mock_service.check_rate_limit.return_value = (True, 0)  # Allow all requests
        mock_service.is_available = False
        mock_redis.return_value = mock_service

        with patch("api.middleware.metrics.record_rate_limit_hit"):
            with patch("api.middleware.metrics.record_api_key_validation"):
                transport = ASGITransport(app=app)
                async with AsyncClient(transport=transport, base_url="http://test") as ac:
                    yield ac

    # Clean up
    app.dependency_overrides.clear()


@pytest.fixture
def mock_openai():
    """Mock OpenAI client for testing."""
    with patch("openai.OpenAI") as mock:
        mock_client = MagicMock()
        mock.return_value = mock_client
        yield mock_client


@pytest.fixture
def sample_audio_path(tmp_path):
    """Create a sample audio file for testing."""
    import numpy as np
    import soundfile as sf

    # Create a simple sine wave
    sample_rate = 16000
    duration = 1.0
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)

    audio_path = tmp_path / "test_audio.wav"
    sf.write(str(audio_path), audio, sample_rate)

    return str(audio_path)


@pytest.fixture
def sample_audio_bytes(sample_audio_path):
    """Get sample audio file as bytes."""
    with open(sample_audio_path, "rb") as f:
        return f.read()


@pytest_asyncio.fixture
async def api_key_record(db_session) -> tuple[str, APIKey]:
    """Create a test API key and return (plain_key, record)."""
    plain_key, api_key = await auth_service.create_api_key(
        db=db_session,
        name="Test API Key",
        created_by="test@example.com",
    )
    return plain_key, api_key


@pytest_asyncio.fixture
async def api_key(api_key_record) -> str:
    """Get plain text API key for testing."""
    plain_key, _ = api_key_record
    return plain_key


@pytest_asyncio.fixture
async def second_api_key_record(db_session) -> tuple[str, APIKey]:
    """Create a second test API key for isolation tests."""
    plain_key, api_key = await auth_service.create_api_key(
        db=db_session,
        name="Second Test API Key",
        created_by="test2@example.com",
    )
    return plain_key, api_key


@pytest_asyncio.fixture
async def second_api_key(second_api_key_record) -> str:
    """Get second plain text API key for testing."""
    plain_key, _ = second_api_key_record
    return plain_key


@pytest_asyncio.fixture
async def authenticated_client(client, api_key) -> AsyncClient:
    """Create an HTTP client with API key authentication."""
    client.headers["X-API-Key"] = api_key
    return client


@pytest_asyncio.fixture
async def test_job(db_session, api_key_record) -> Job:
    """Create a test job in queued status."""
    from datetime import datetime, timezone, timedelta

    _, api_key = api_key_record
    job = Job(
        id=uuid.uuid4(),
        api_key_id=api_key.id,
        status="queued",
        progress=0,
        original_filename="test_audio.wav",
        file_path="/tmp/test_audio.wav",
        file_size_bytes=16000,
        options={"romanize": False, "run_audit": True},
        call_metadata={},
        expires_at=datetime.now(timezone.utc) + timedelta(hours=24),
    )
    db_session.add(job)
    await db_session.commit()
    await db_session.refresh(job)
    return job


@pytest_asyncio.fixture
async def completed_job(db_session, api_key_record) -> Job:
    """Create a completed test job with results."""
    from datetime import datetime, timezone, timedelta

    _, api_key = api_key_record
    job = Job(
        id=uuid.uuid4(),
        api_key_id=api_key.id,
        status="completed",
        progress=100,
        original_filename="test_audio.wav",
        file_path="/tmp/test_audio.wav",
        file_size_bytes=16000,
        options={"romanize": False, "run_audit": True},
        call_metadata={},
        result={
            "transcription": {
                "merged_transcript": "Test transcript content",
                "audio_duration_seconds": 60.5,
            },
            "metadata": {
                "preprocessing_applied": True,
                "diarization_applied": True,
                "speaker_count": 2,
            },
            "audit": {
                "razt_violations": [],
                "quality_score": {
                    "overall_score": 85,
                    "grade": "B",
                },
            },
        },
        processing_time_seconds=45.2,
        created_at=datetime.now(timezone.utc) - timedelta(minutes=5),
        started_at=datetime.now(timezone.utc) - timedelta(minutes=4),
        completed_at=datetime.now(timezone.utc),
        expires_at=datetime.now(timezone.utc) + timedelta(hours=24),
    )
    db_session.add(job)
    await db_session.commit()
    await db_session.refresh(job)
    return job


@pytest_asyncio.fixture
async def failed_job(db_session, api_key_record) -> Job:
    """Create a failed test job."""
    from datetime import datetime, timezone, timedelta

    _, api_key = api_key_record
    job = Job(
        id=uuid.uuid4(),
        api_key_id=api_key.id,
        status="failed",
        progress=35,
        original_filename="test_audio.wav",
        file_path="/tmp/test_audio.wav",
        file_size_bytes=16000,
        options={"romanize": False, "run_audit": True},
        call_metadata={},
        error_message="Processing timeout exceeded",
        created_at=datetime.now(timezone.utc) - timedelta(minutes=20),
        started_at=datetime.now(timezone.utc) - timedelta(minutes=19),
        completed_at=datetime.now(timezone.utc),
        expires_at=datetime.now(timezone.utc) + timedelta(hours=24),
    )
    db_session.add(job)
    await db_session.commit()
    await db_session.refresh(job)
    return job


@pytest_asyncio.fixture
async def other_user_job(db_session, second_api_key_record) -> Job:
    """Create a job belonging to a different API key (for isolation tests)."""
    from datetime import datetime, timezone, timedelta

    _, api_key = second_api_key_record
    job = Job(
        id=uuid.uuid4(),
        api_key_id=api_key.id,
        status="completed",
        progress=100,
        original_filename="other_audio.wav",
        file_path="/tmp/other_audio.wav",
        file_size_bytes=32000,
        options={},
        call_metadata={},
        result={"transcription": {"merged_transcript": "Other user's transcript"}},
        expires_at=datetime.now(timezone.utc) + timedelta(hours=24),
    )
    db_session.add(job)
    await db_session.commit()
    await db_session.refresh(job)
    return job
