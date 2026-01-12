# CallScore API Documentation

**Version:** 1.0.0

---

## Table of Contents

1. [Overview](#overview)
2. [Authentication](#authentication)
3. [API Endpoints](#api-endpoints)
4. [Request Parameters](#request-parameters)
5. [Response Schema](#response-schema)
6. [Quality Scoring System](#quality-scoring-system)
7. [RAZT Compliance](#razt-compliance)
8. [Code Examples](#code-examples)
9. [Error Handling](#error-handling)
10. [Rate Limits](#rate-limits)

---

## Overview

The CallScore API provides automated transcription and quality assessment for sales call recordings. The system processes audio files and delivers:

| Feature | Description |
|---------|-------------|
| **Transcription** | Accurate multilingual transcription with speaker identification |
| **Quality Audit** | Comprehensive scoring on 21 quality parameters (100 points) |
| **RAZT Compliance** | Red Alert / Zero Tolerance violation detection |
| **Processing Time** | Approximately 5-8 minutes per 10-minute call |

### Supported Audio Formats

| Format | Extension | Max Size |
|--------|-----------|----------|
| WAV | `.wav` | 500 MB |
| MP3 | `.mp3` | 500 MB |
| M4A | `.m4a` | 500 MB |
| OGG | `.ogg` | 500 MB |
| FLAC | `.flac` | 500 MB |
| WebM | `.webm` | 500 MB |

---

## Authentication

All API requests require authentication via API key in the request header.

**Header Format:**
```
X-API-Key: <your-api-key>
```

**Generate an API Key:**
```bash
python scripts/create_api_key.py create --name "Your Client Name"
```

**Configuration:**

| Parameter | Value |
|-----------|-------|
| API Key | `sk-callscore-xxxxxxxxxxxxx` (generated) |
| Base URL | `https://your-deployment-url.com` |

---

## API Endpoints

### 1. Submit Audio for Processing

**Endpoint:** `POST /process`

Uploads an audio file for transcription and quality audit.

**Request Headers:**
```
Content-Type: multipart/form-data
X-API-Key: <your-api-key>
```

**Request Body (multipart/form-data):**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `file` | File | Yes | Audio file to process |
| `options` | JSON | No | Processing options |
| `metadata` | JSON | No | Call metadata for context |

**Response:** `202 Accepted`
```json
{
    "job_id": "8887ace1-77d9-4033-afa9-7763c42202e4",
    "status": "queued",
    "created_at": "2024-01-08T08:28:45.030473Z",
    "message": "Job queued for processing"
}
```

---

### 2. Check Job Status

**Endpoint:** `GET /status/{job_id}`

Retrieves the current processing status of a submitted job.

**Response:** `200 OK`
```json
{
    "job_id": "8887ace1-77d9-4033-afa9-7763c42202e4",
    "status": "processing",
    "progress": 70,
    "stage": "transcription_complete",
    "created_at": "2024-01-08T08:28:45.030473Z",
    "started_at": "2024-01-08T08:28:45.168413Z",
    "estimated_completion": null
}
```

**Status Values:**

| Status | Description |
|--------|-------------|
| `queued` | Job is waiting in queue |
| `processing` | Job is being processed |
| `completed` | Processing finished successfully |
| `failed` | Processing failed (check error_message) |

**Processing Stages:**

| Stage | Progress | Description |
|-------|----------|-------------|
| `initializing` | 0-5% | Setting up job |
| `loading_models` | 5-10% | Loading AI models |
| `transcription` | 10-70% | Dual-model transcription |
| `transcription_complete` | 70% | Transcription finished |
| `merging` | 70-85% | Merging transcripts |
| `merging_complete` | 85% | Merge complete |
| `auditing` | 85-100% | Quality audit |
| `completed` | 100% | All processing complete |

---

### 3. Get Job Result

**Endpoint:** `GET /result/{job_id}`

Retrieves the complete result after processing is finished.

**Response:** `200 OK`

See [Response Schema](#response-schema) for complete structure.

---

## Request Parameters

### Processing Options

```json
{
    "run_audit": true,
    "romanize": false
}
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `run_audit` | boolean | `true` | Enable quality audit and RAZT check |
| `romanize` | boolean | `false` | Output transcript in Roman script |

### Call Metadata

Providing metadata improves audit accuracy and enables disposition verification.

```json
{
    "owner_email": "rep@company.com",
    "call_type": "outbound",
    "disposition": "Interested",
    "sub_disposition": "Follow-up scheduled",
    "call_start_time": "2024-01-08T10:30:00Z"
}
```

| Field | Type | Description |
|-------|------|-------------|
| `owner_email` | string | Email of the assigned sales representative |
| `call_type` | string | `inbound` or `outbound` |
| `disposition` | string | Marked disposition from CRM |
| `sub_disposition` | string | Sub-disposition category |
| `call_start_time` | datetime | Call start time (ISO 8601 format) |

---

## Response Schema

### Complete Result Structure

```json
{
    "job_id": "8887ace1-77d9-4033-afa9-7763c42202e4",
    "status": "completed",
    "created_at": "2024-01-08T08:28:45.030473Z",
    "completed_at": "2024-01-08T08:34:41.966000Z",
    "processing_time_seconds": 356.9,
    "transcription": {
        "merged_transcript": "[00:00] Assigned Counselor: Hello...",
        "audio_duration_seconds": 680.5
    },
    "audit": {
        "razt": {
            "has_zt_violation": false,
            "has_ra_violation": false,
            "violations": [],
            "summary": "No RAZT violations detected"
        },
        "quality": {
            "total_score": 70,
            "grade": "C",
            "parameters": [...],
            "strengths": ["Good rapport building", "Clear explanation"],
            "improvements": ["Work on objection handling"]
        },
        "overall_recommendation": "Coaching Required",
        "disposition_verification": null
    },
    "metadata": {
        "audio_file": "call_recording.mp3",
        "file_size_bytes": 12345678,
        "preprocessing_applied": true,
        "diarization_applied": true,
        "speaker_count": 2
    }
}
```

### Quality Parameter Object

```json
{
    "id": 1,
    "name": "Call Opening",
    "max_score": 2,
    "score": 2,
    "verdict": "No Markdown",
    "evidence": null,
    "improvement": null
}
```

| Field | Description |
|-------|-------------|
| `id` | Parameter ID (1-21) |
| `name` | Parameter name |
| `max_score` | Maximum points possible |
| `score` | Points awarded |
| `verdict` | `No Markdown`, `Minor Markdown`, or `Markdown` |
| `evidence` | Quote from transcript (if markdown) |
| `improvement` | Suggested improvement (if markdown) |

---

## Quality Scoring System

### Grade Scale

| Grade | Score Range | Recommendation |
|-------|-------------|----------------|
| **A** | 90-100 | Pass |
| **B** | 80-89 | Pass |
| **C** | 70-79 | Coaching Required |
| **D** | 60-69 | Coaching Required |
| **F** | 0-59 | Fail |

### 21 Quality Parameters

| ID | Parameter | Max Score |
|----|-----------|-----------|
| 1 | Call Opening | 2 |
| 2 | Probing/Profiling | 5 |
| 3 | Need Generated | 5 |
| 4 | Premium Plan Justification | 10 |
| 5 | Features & Benefits | 8 |
| 6 | Information Accuracy | 2 |
| 7 | Competitor Benchmarking | 5 |
| 8 | Sales Driven Call | 6 |
| 9 | Expert/Product Credibility | 10 |
| 10 | EMI/Payment Options | 5 |
| 11 | Objection Handling | 6 |
| 12 | Address All Queries | 2 |
| 13 | Urgency Creation | 5 |
| 14 | Communication Parameters | 3 |
| 15 | Enthusiasm | 5 |
| 16 | Referral Pitch | 2 |
| 17 | Documentation - Notes | 2 |
| 18 | Documentation - Lead Stage | 4 |
| 19 | Closing | 5 |
| 20 | Up-Selling | 3 |
| 21 | Call Control | 5 |
| | **Total** | **100** |

---

## RAZT Compliance

### Zero Tolerance (ZT) Violations

Immediate action required. These violations result in automatic fail.

- Financial fraud / collecting card details
- Profanity & misbehavior with customer
- Argumentative / abrupt call handling
- Unauthorized discount offers
- Discriminatory remarks

### Red Alert (RA) Violations

Requires management review.

- Talking ill about company/colleagues
- Mis-selling / incorrect information
- Dead air / blank calls
- Incorrect disposition
- Policy violations

---

## Code Examples

### cURL

```bash
# Submit audio for processing
curl -X POST https://your-api-url.com/process \
    -H "X-API-Key: sk-callscore-xxxxxxxxxxxxx" \
    -F "file=@/path/to/call_recording.mp3" \
    -F 'options={"run_audit": true}' \
    -F 'metadata={"owner_email": "rep@company.com", "call_type": "outbound", "disposition": "Interested"}'

# Check status
curl https://your-api-url.com/status/{job_id} \
    -H "X-API-Key: sk-callscore-xxxxxxxxxxxxx"

# Get result
curl https://your-api-url.com/result/{job_id} \
    -H "X-API-Key: sk-callscore-xxxxxxxxxxxxx"
```

### Python

```python
import requests
import time
import json

API_KEY = "sk-callscore-xxxxxxxxxxxxx"
BASE_URL = "https://your-api-url.com"

headers = {"X-API-Key": API_KEY}

# 1. Submit audio file
def submit_audio(file_path, metadata=None):
    with open(file_path, "rb") as f:
        files = {"file": f}
        data = {
            "options": json.dumps({"run_audit": True}),
        }
        if metadata:
            data["metadata"] = json.dumps(metadata)

        response = requests.post(
            f"{BASE_URL}/process",
            headers=headers,
            files=files,
            data=data
        )
    return response.json()

# 2. Poll for completion
def wait_for_completion(job_id, poll_interval=30):
    while True:
        response = requests.get(
            f"{BASE_URL}/status/{job_id}",
            headers=headers
        )
        status_data = response.json()

        print(f"Status: {status_data['status']} | Progress: {status_data.get('progress', 0)}%")

        if status_data["status"] in ["completed", "failed"]:
            return status_data

        time.sleep(poll_interval)

# 3. Get result
def get_result(job_id):
    response = requests.get(
        f"{BASE_URL}/result/{job_id}",
        headers=headers
    )
    return response.json()

# Usage
if __name__ == "__main__":
    # Submit with metadata
    metadata = {
        "owner_email": "rep@company.com",
        "call_type": "outbound",
        "disposition": "Interested",
        "sub_disposition": "Follow-up scheduled"
    }

    job = submit_audio("call_recording.mp3", metadata)
    print(f"Job submitted: {job['job_id']}")

    # Wait for completion
    status = wait_for_completion(job["job_id"])

    if status["status"] == "completed":
        result = get_result(job["job_id"])
        print(f"Score: {result['audit']['quality']['total_score']}/100")
        print(f"Grade: {result['audit']['quality']['grade']}")
    else:
        print(f"Job failed: {status.get('error_message')}")
```

### JavaScript (Node.js)

```javascript
const axios = require('axios');
const FormData = require('form-data');
const fs = require('fs');

const API_KEY = 'sk-callscore-xxxxxxxxxxxxx';
const BASE_URL = 'https://your-api-url.com';

const headers = { 'X-API-Key': API_KEY };

// Submit audio
async function submitAudio(filePath, metadata = null) {
    const form = new FormData();
    form.append('file', fs.createReadStream(filePath));
    form.append('options', JSON.stringify({ run_audit: true }));
    if (metadata) {
        form.append('metadata', JSON.stringify(metadata));
    }

    const response = await axios.post(`${BASE_URL}/process`, form, {
        headers: { ...headers, ...form.getHeaders() }
    });
    return response.data;
}

// Check status
async function checkStatus(jobId) {
    const response = await axios.get(`${BASE_URL}/status/${jobId}`, { headers });
    return response.data;
}

// Get result
async function getResult(jobId) {
    const response = await axios.get(`${BASE_URL}/result/${jobId}`, { headers });
    return response.data;
}

// Poll until complete
async function waitForCompletion(jobId, intervalMs = 30000) {
    while (true) {
        const status = await checkStatus(jobId);
        console.log(`Status: ${status.status} | Progress: ${status.progress || 0}%`);

        if (status.status === 'completed' || status.status === 'failed') {
            return status;
        }
        await new Promise(resolve => setTimeout(resolve, intervalMs));
    }
}
```

---

## Error Handling

### HTTP Status Codes

| Code | Description |
|------|-------------|
| `200` | Success |
| `202` | Accepted (job queued) |
| `400` | Bad request (invalid parameters) |
| `401` | Unauthorized (invalid API key) |
| `404` | Not found (job doesn't exist) |
| `413` | Payload too large (file > 500MB) |
| `429` | Too many requests (rate limited) |
| `500` | Internal server error |

### Error Response Format

```json
{
    "detail": "Error description"
}
```

### Failed Job Response

```json
{
    "job_id": "...",
    "status": "failed",
    "error_message": "Description of what went wrong",
    "created_at": "...",
    "failed_at": "..."
}
```

---

## Rate Limits

| Limit Type | Value |
|------------|-------|
| Requests per minute | 10 |
| Requests per day | 1,000 |
| Max file size | 500 MB |
| Max concurrent jobs | 5 |

When rate limited, the API returns `429 Too Many Requests`. Implement exponential backoff in your integration.

---

## Support

For technical assistance, please open an issue on the [GitHub repository](https://github.com/your-org/callscore/issues).
