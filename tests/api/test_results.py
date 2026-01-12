"""Tests for the /result endpoint."""

import uuid

import pytest


@pytest.mark.asyncio
async def test_result_returns_completed_job_results(client, api_key, completed_job):
    """Test that /result returns results for completed job."""
    response = await client.get(
        f"/result/{completed_job.id}",
        headers={"X-API-Key": api_key},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["job_id"] == str(completed_job.id)
    assert data["status"] == "completed"
    assert "transcription" in data
    assert data["transcription"]["merged_transcript"] == "Test transcript content"
    assert data["transcription"]["audio_duration_seconds"] == 60.5


@pytest.mark.asyncio
async def test_result_returns_error_for_failed_job(client, api_key, failed_job):
    """Test that /result returns error info for failed job."""
    response = await client.get(
        f"/result/{failed_job.id}",
        headers={"X-API-Key": api_key},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["job_id"] == str(failed_job.id)
    assert data["status"] == "failed"
    # Error can be in either 'error' dict or 'error_message' field
    assert "error" in data or "error_message" in data
    error_msg = data.get("error", {}).get("message", "") or data.get("error_message", "")
    assert "Processing timeout exceeded" in error_msg


@pytest.mark.asyncio
async def test_result_returns_400_for_incomplete_job(client, api_key, test_job):
    """Test that /result returns 400 for job not yet completed."""
    response = await client.get(
        f"/result/{test_job.id}",
        headers={"X-API-Key": api_key},
    )

    assert response.status_code == 400
    data = response.json()
    # Check for various possible error messages
    detail = data["detail"].lower()
    assert "not ready" in detail or "not complete" in detail or "not completed" in detail


@pytest.mark.asyncio
async def test_result_returns_404_for_nonexistent_job(client, api_key):
    """Test that /result returns 404 for non-existent job."""
    fake_job_id = uuid.uuid4()
    response = await client.get(
        f"/result/{fake_job_id}",
        headers={"X-API-Key": api_key},
    )

    assert response.status_code == 404
    data = response.json()
    assert "not found" in data["detail"].lower()
