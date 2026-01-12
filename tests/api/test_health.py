"""Tests for health check endpoint."""

import pytest
from unittest.mock import patch, MagicMock


@pytest.mark.asyncio
async def test_health_check_healthy(client):
    """Test health check returns healthy status when all services are up."""
    # Mock Redis to return healthy
    mock_redis = MagicMock()
    mock_redis.ping.return_value = True

    with patch("api.routers.health.redis.from_url", return_value=mock_redis):
        response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["version"] == "1.0.0"
    assert "database" in data
    assert "redis" in data
    assert "celery" in data
    assert "openai" in data


@pytest.mark.asyncio
async def test_root_endpoint(client):
    """Test root endpoint returns API info."""
    response = await client.get("/")

    assert response.status_code == 200
    data = response.json()
    assert "name" in data
    assert "version" in data
    assert "description" in data


@pytest.mark.asyncio
async def test_health_check_redis_unhealthy(client):
    """Test health check handles Redis failure gracefully."""
    # Mock Redis to raise an exception
    with patch("api.routers.health.redis.from_url", side_effect=Exception("Connection refused")):
        response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()
    assert data["redis"] == "unhealthy"
