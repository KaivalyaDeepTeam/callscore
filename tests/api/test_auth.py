"""Tests for authentication and API key handling."""

import pytest
from unittest.mock import patch, AsyncMock


@pytest.mark.asyncio
async def test_process_requires_api_key(client):
    """Test that process endpoint requires API key."""
    response = await client.post("/process")

    assert response.status_code == 401
    data = response.json()
    assert "API key" in data["detail"]


@pytest.mark.asyncio
async def test_process_rejects_invalid_api_key(client):
    """Test that process endpoint rejects invalid API key."""
    response = await client.post(
        "/process",
        headers={"X-API-Key": "invalid-key"},
    )

    assert response.status_code == 401
    data = response.json()
    assert "Invalid" in data["detail"] or "expired" in data["detail"]


@pytest.mark.asyncio
async def test_status_requires_api_key(client):
    """Test that status endpoint requires API key."""
    response = await client.get("/status/some-job-id")

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_results_requires_api_key(client):
    """Test that results endpoint requires API key."""
    response = await client.get("/result/some-job-id")

    assert response.status_code == 401
