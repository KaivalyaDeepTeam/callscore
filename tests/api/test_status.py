"""Tests for the /status endpoint."""

import uuid

import pytest


@pytest.mark.asyncio
async def test_status_returns_job_status(client, api_key, test_job):
    """Test that /status returns job status for valid job."""
    response = await client.get(
        f"/status/{test_job.id}",
        headers={"X-API-Key": api_key},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["job_id"] == str(test_job.id)
    assert data["status"] == "queued"
    assert data["progress"] == 0
    assert "created_at" in data


@pytest.mark.asyncio
async def test_status_returns_404_for_nonexistent_job(client, api_key):
    """Test that /status returns 404 for non-existent job."""
    fake_job_id = uuid.uuid4()
    response = await client.get(
        f"/status/{fake_job_id}",
        headers={"X-API-Key": api_key},
    )

    assert response.status_code == 404
    data = response.json()
    assert "not found" in data["detail"].lower()


@pytest.mark.asyncio
async def test_status_returns_401_without_api_key(client, test_job):
    """Test that /status returns 401 without API key."""
    response = await client.get(f"/status/{test_job.id}")

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_status_returns_progress_and_stage(client, api_key, db_session, test_job):
    """Test that /status returns progress and stage information."""
    # Update job to processing state
    test_job.status = "processing"
    test_job.progress = 45
    test_job.stage = "transcription"
    await db_session.commit()

    response = await client.get(
        f"/status/{test_job.id}",
        headers={"X-API-Key": api_key},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "processing"
    assert data["progress"] == 45
    assert data["stage"] == "transcription"
