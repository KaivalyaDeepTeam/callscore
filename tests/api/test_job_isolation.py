"""Tests for job isolation between API keys (multi-tenancy)."""

import pytest


@pytest.mark.asyncio
async def test_api_key_cannot_see_other_jobs_via_status(client, api_key, other_user_job):
    """Test that API key A cannot see API key B's jobs via /status."""
    # api_key belongs to first user, other_user_job belongs to second user
    response = await client.get(
        f"/status/{other_user_job.id}",
        headers={"X-API-Key": api_key},
    )

    # Should return 404, not the job
    assert response.status_code == 404
    data = response.json()
    assert "not found" in data["detail"].lower()


@pytest.mark.asyncio
async def test_api_key_cannot_see_other_jobs_via_result(client, api_key, other_user_job):
    """Test that API key A cannot see API key B's jobs via /result."""
    # api_key belongs to first user, other_user_job belongs to second user
    response = await client.get(
        f"/result/{other_user_job.id}",
        headers={"X-API-Key": api_key},
    )

    # Should return 404, not the job result
    assert response.status_code == 404
    data = response.json()
    assert "not found" in data["detail"].lower()


@pytest.mark.asyncio
async def test_owner_can_see_own_jobs_via_status(client, api_key, test_job):
    """Test that an API key can see its own jobs via /status."""
    response = await client.get(
        f"/status/{test_job.id}",
        headers={"X-API-Key": api_key},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["job_id"] == str(test_job.id)


@pytest.mark.asyncio
async def test_owner_can_see_own_jobs_via_result(client, api_key, completed_job):
    """Test that an API key can see its own completed jobs via /result."""
    response = await client.get(
        f"/result/{completed_job.id}",
        headers={"X-API-Key": api_key},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["job_id"] == str(completed_job.id)
    assert "transcription" in data
