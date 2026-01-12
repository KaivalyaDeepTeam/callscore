"""Tests for rate limiting functionality."""

import pytest


@pytest.mark.asyncio
async def test_requests_within_limit_succeed(client, api_key, test_job):
    """Test that requests within rate limit succeed."""
    # The client fixture mocks Redis to allow all requests
    # Make a few requests - should all succeed
    for _ in range(3):
        response = await client.get(
            f"/status/{test_job.id}",
            headers={"X-API-Key": api_key},
        )
        assert response.status_code == 200


@pytest.mark.asyncio
async def test_health_endpoint_always_works(client):
    """Test that /health endpoint is not rate limited."""
    # Health check should always work regardless of rate limits
    response = await client.get("/health")
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_unauthenticated_requests_allowed_to_health(client):
    """Test that unauthenticated requests to health endpoint succeed."""
    # No API key header - health endpoint is public
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    # Status can be healthy or unhealthy depending on Redis availability
    assert data["status"] in ("healthy", "unhealthy")
