"""End-to-end tests for the complete job workflow."""

import io
import uuid
from unittest.mock import patch, MagicMock

import pytest


@pytest.mark.asyncio
@pytest.mark.integration
async def test_full_job_workflow(client, api_key, sample_audio_bytes, db_session):
    """
    Test complete job workflow: upload -> status polling -> result retrieval.

    This test mocks the Celery task but tests the full API flow.
    """
    # Step 1: Upload file and create job
    with patch("worker.tasks.process_audio_task") as mock_task:
        mock_task.delay.return_value = MagicMock(id="celery-task-123")

        upload_response = await client.post(
            "/process",
            headers={"X-API-Key": api_key},
            files={"file": ("test_audio.wav", io.BytesIO(sample_audio_bytes), "audio/wav")},
            data={
                "options": '{"romanize": false, "run_audit": true}',
                "metadata": '{"owner_email": "test@example.com"}',
            },
        )

    assert upload_response.status_code == 202
    upload_data = upload_response.json()
    job_id = upload_data["job_id"]
    assert upload_data["status"] == "queued"

    # Step 2: Check job status (should be queued initially)
    status_response = await client.get(
        f"/status/{job_id}",
        headers={"X-API-Key": api_key},
    )

    assert status_response.status_code == 200
    status_data = status_response.json()
    assert status_data["job_id"] == job_id
    assert status_data["status"] == "queued"
    assert status_data["progress"] == 0

    # Step 3: Simulate job completion by updating database directly
    from api.db.models import Job
    from sqlalchemy import select
    from datetime import datetime, timezone

    result = await db_session.execute(
        select(Job).where(Job.id == uuid.UUID(job_id))
    )
    job = result.scalar_one()

    # Update job to completed state
    job.status = "completed"
    job.progress = 100
    job.completed_at = datetime.now(timezone.utc)
    job.processing_time_seconds = 45.5
    job.result = {
        "transcription": {
            "merged_transcript": "Hello, this is a test call transcript.",
            "audio_duration_seconds": 60.0,
        },
        "metadata": {
            "preprocessing_applied": True,
            "diarization_applied": True,
            "speaker_count": 2,
        },
        "audit": {
            "razt_violations": [],
            "quality_score": {
                "overall_score": 90,
                "grade": "A",
            },
        },
    }
    await db_session.commit()

    # Step 4: Check status shows completed
    status_response = await client.get(
        f"/status/{job_id}",
        headers={"X-API-Key": api_key},
    )

    assert status_response.status_code == 200
    status_data = status_response.json()
    assert status_data["status"] == "completed"
    assert status_data["progress"] == 100

    # Step 5: Retrieve results
    result_response = await client.get(
        f"/result/{job_id}",
        headers={"X-API-Key": api_key},
    )

    assert result_response.status_code == 200
    result_data = result_response.json()
    assert result_data["job_id"] == job_id
    assert result_data["status"] == "completed"
    assert "transcription" in result_data
    assert result_data["transcription"]["merged_transcript"] == "Hello, this is a test call transcript."


@pytest.mark.asyncio
@pytest.mark.integration
async def test_job_failure_workflow(client, api_key, sample_audio_bytes, db_session):
    """Test workflow when job fails during processing."""
    # Step 1: Upload file
    with patch("worker.tasks.process_audio_task") as mock_task:
        mock_task.delay.return_value = MagicMock(id="celery-task-456")

        upload_response = await client.post(
            "/process",
            headers={"X-API-Key": api_key},
            files={"file": ("test.wav", io.BytesIO(sample_audio_bytes), "audio/wav")},
            data={"options": "{}", "metadata": "{}"},
        )

    job_id = upload_response.json()["job_id"]

    # Step 2: Simulate job failure
    from api.db.models import Job
    from sqlalchemy import select
    from datetime import datetime, timezone

    result = await db_session.execute(
        select(Job).where(Job.id == uuid.UUID(job_id))
    )
    job = result.scalar_one()

    job.status = "failed"
    job.progress = 35
    job.error_message = "GPU memory allocation failed"
    job.completed_at = datetime.now(timezone.utc)
    await db_session.commit()

    # Step 3: Check status shows failed
    status_response = await client.get(
        f"/status/{job_id}",
        headers={"X-API-Key": api_key},
    )

    assert status_response.status_code == 200
    assert status_response.json()["status"] == "failed"

    # Step 4: Get result shows error
    result_response = await client.get(
        f"/result/{job_id}",
        headers={"X-API-Key": api_key},
    )

    assert result_response.status_code == 200
    result_data = result_response.json()
    assert result_data["status"] == "failed"
    # Error can be in either 'error' dict or 'error_message' field
    assert "error" in result_data or "error_message" in result_data
    error_msg = result_data.get("error", {}).get("message", "") or result_data.get("error_message", "")
    assert "GPU memory allocation failed" in error_msg


@pytest.mark.asyncio
@pytest.mark.integration
async def test_concurrent_jobs_isolation(client, api_key, second_api_key, sample_audio_bytes, db_session):
    """Test that concurrent jobs from different API keys remain isolated."""
    # Create job with first API key
    with patch("worker.tasks.process_audio_task") as mock_task:
        mock_task.delay.return_value = MagicMock(id="task-1")

        response1 = await client.post(
            "/process",
            headers={"X-API-Key": api_key},
            files={"file": ("test1.wav", io.BytesIO(sample_audio_bytes), "audio/wav")},
            data={"options": "{}", "metadata": "{}"},
        )

    job_id_1 = response1.json()["job_id"]

    # Create job with second API key
    with patch("worker.tasks.process_audio_task") as mock_task:
        mock_task.delay.return_value = MagicMock(id="task-2")

        response2 = await client.post(
            "/process",
            headers={"X-API-Key": second_api_key},
            files={"file": ("test2.wav", io.BytesIO(sample_audio_bytes), "audio/wav")},
            data={"options": "{}", "metadata": "{}"},
        )

    job_id_2 = response2.json()["job_id"]

    # First API key can see job 1 but not job 2
    status1_response = await client.get(
        f"/status/{job_id_1}",
        headers={"X-API-Key": api_key},
    )
    assert status1_response.status_code == 200

    status2_response = await client.get(
        f"/status/{job_id_2}",
        headers={"X-API-Key": api_key},
    )
    assert status2_response.status_code == 404

    # Second API key can see job 2 but not job 1
    status1_response = await client.get(
        f"/status/{job_id_1}",
        headers={"X-API-Key": second_api_key},
    )
    assert status1_response.status_code == 404

    status2_response = await client.get(
        f"/status/{job_id_2}",
        headers={"X-API-Key": second_api_key},
    )
    assert status2_response.status_code == 200
