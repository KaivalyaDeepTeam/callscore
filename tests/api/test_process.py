"""Tests for the /process endpoint."""

import io
import json
from unittest.mock import patch, MagicMock

import pytest


@pytest.mark.asyncio
async def test_process_valid_upload_creates_job(client, api_key, sample_audio_bytes):
    """Test that valid file upload creates a job with status='queued'."""
    with patch("worker.tasks.process_audio_task") as mock_task:
        mock_task.delay.return_value = MagicMock(id="celery-task-123")

        response = await client.post(
            "/process",
            headers={"X-API-Key": api_key},
            files={"file": ("test_audio.wav", io.BytesIO(sample_audio_bytes), "audio/wav")},
            data={"options": "{}", "metadata": "{}"},
        )

    assert response.status_code == 202
    data = response.json()
    assert "job_id" in data
    assert data["status"] == "queued"
    assert "created_at" in data


@pytest.mark.asyncio
async def test_process_invalid_extension_returns_400(client, api_key):
    """Test that invalid file extension returns 400."""
    response = await client.post(
        "/process",
        headers={"X-API-Key": api_key},
        files={"file": ("test.txt", io.BytesIO(b"not audio"), "text/plain")},
        data={"options": "{}", "metadata": "{}"},
    )

    assert response.status_code == 400
    data = response.json()
    assert "Unsupported file format" in data["detail"] or "unsupported" in data["detail"].lower()


@pytest.mark.asyncio
async def test_process_invalid_json_options_returns_400(client, api_key, sample_audio_bytes):
    """Test that invalid JSON in options returns 400."""
    with patch("worker.tasks.process_audio_task"):
        response = await client.post(
            "/process",
            headers={"X-API-Key": api_key},
            files={"file": ("test.wav", io.BytesIO(sample_audio_bytes), "audio/wav")},
            data={"options": "not valid json", "metadata": "{}"},
        )

    assert response.status_code == 400
    data = response.json()
    assert "Invalid options format" in data["detail"]


@pytest.mark.asyncio
async def test_process_invalid_json_metadata_returns_400(client, api_key, sample_audio_bytes):
    """Test that invalid JSON in metadata returns 400."""
    with patch("worker.tasks.process_audio_task"):
        response = await client.post(
            "/process",
            headers={"X-API-Key": api_key},
            files={"file": ("test.wav", io.BytesIO(sample_audio_bytes), "audio/wav")},
            data={"options": "{}", "metadata": "not valid json"},
        )

    assert response.status_code == 400
    data = response.json()
    assert "Invalid metadata format" in data["detail"]


@pytest.mark.asyncio
async def test_process_missing_api_key_returns_401(client, sample_audio_bytes):
    """Test that missing API key returns 401."""
    response = await client.post(
        "/process",
        files={"file": ("test.wav", io.BytesIO(sample_audio_bytes), "audio/wav")},
        data={"options": "{}", "metadata": "{}"},
    )

    assert response.status_code == 401
    data = response.json()
    assert "API key" in data["detail"]


@pytest.mark.asyncio
async def test_process_invalid_api_key_returns_401(client, sample_audio_bytes):
    """Test that invalid API key returns 401."""
    response = await client.post(
        "/process",
        headers={"X-API-Key": "invalid-key-123"},
        files={"file": ("test.wav", io.BytesIO(sample_audio_bytes), "audio/wav")},
        data={"options": "{}", "metadata": "{}"},
    )

    assert response.status_code == 401
    data = response.json()
    assert "Invalid" in data["detail"] or "expired" in data["detail"]


@pytest.mark.asyncio
async def test_process_returns_job_id(client, api_key, sample_audio_bytes):
    """Test that response includes job_id."""
    with patch("worker.tasks.process_audio_task") as mock_task:
        mock_task.delay.return_value = MagicMock(id="celery-task-123")

        response = await client.post(
            "/process",
            headers={"X-API-Key": api_key},
            files={"file": ("test.wav", io.BytesIO(sample_audio_bytes), "audio/wav")},
            data={"options": "{}", "metadata": "{}"},
        )

    assert response.status_code == 202
    data = response.json()
    assert "job_id" in data
    # job_id should be a valid UUID
    import uuid
    uuid.UUID(data["job_id"])  # Raises if invalid


@pytest.mark.asyncio
async def test_process_with_options(client, api_key, sample_audio_bytes):
    """Test processing with custom options."""
    with patch("worker.tasks.process_audio_task") as mock_task:
        mock_task.delay.return_value = MagicMock(id="celery-task-123")

        options = {"romanize": True, "run_audit": False}
        response = await client.post(
            "/process",
            headers={"X-API-Key": api_key},
            files={"file": ("test.wav", io.BytesIO(sample_audio_bytes), "audio/wav")},
            data={"options": json.dumps(options), "metadata": "{}"},
        )

    assert response.status_code == 202
    # Verify task was called with correct options
    mock_task.delay.assert_called_once()
    call_kwargs = mock_task.delay.call_args.kwargs
    assert call_kwargs["options"]["romanize"] is True
    assert call_kwargs["options"]["run_audit"] is False
