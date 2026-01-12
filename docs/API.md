# Sales AI Assistant - API Documentation

Complete API reference for integrating with the Sales AI Assistant transcription and audit service.

## Base URL

```
Production: https://api.your-domain.com
Development: http://localhost:8000
```

## Authentication

All API requests require authentication via API key in the header:

```
X-API-Key: sk-sales-xxxxxxxxxxxxx
```

### Obtaining an API Key

Contact your account manager to receive an API key. Each key is:
- Unique to your organization
- Rate-limited based on your plan
- Revocable at any time

### Security Best Practices

- Never expose API keys in client-side code
- Store keys in environment variables or secure vaults
- Rotate keys periodically
- Use HTTPS for all API calls

---

## Endpoints

### Health Check

Check API service health and dependencies.

```
GET /health
```

**Authentication:** Not required

**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "database": "healthy",
  "redis": "healthy",
  "celery": "healthy",
  "openai": "healthy"
}
```

**Status Values:**
- `healthy` - All systems operational
- `degraded` - Some non-critical services unavailable
- `unhealthy` - Critical services down

---

### Submit Audio for Processing

Upload an audio file for transcription and optional audit.

```
POST /process
```

**Authentication:** Required

**Content-Type:** `multipart/form-data`

**Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `file` | File | Yes | Audio file (WAV, MP3, M4A, OGG, FLAC, WebM) |
| `options` | JSON String | No | Processing options |
| `metadata` | JSON String | No | Call metadata for audit |

**Options Schema:**
```json
{
  "run_audit": true,           // Enable RAZT + Quality audit (default: true)
  "romanize": false,           // Output in Roman script (default: false)
  "merge_model": "gpt-4o",     // Merge model: gpt-4o, gpt-5.2, o1
  "audit_model": "o1"          // Audit model: o1, gpt-4o, gpt-5.2
}
```

**Metadata Schema:**
```json
{
  "ownerEmail": "counselor@company.com",
  "callType": "outbound",
  "callDuration": 1202,
  "disposition": "Interested",
  "subDisposition": "Hot Lead",
  "callNote": "Student preparing for exam"
}
```

**Example Request:**
```bash
curl -X POST https://api.example.com/process \
  -H "X-API-Key: sk-sales-xxxxxxxxxxxxx" \
  -F "file=@call_recording.wav" \
  -F 'options={"run_audit": true, "audit_model": "o1"}' \
  -F 'metadata={"disposition": "Interested", "callType": "outbound"}'
```

**Success Response (202 Accepted):**
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "queued",
  "created_at": "2025-01-08T12:00:00Z",
  "message": "Job queued for processing"
}
```

**Error Responses:**

| Code | Description |
|------|-------------|
| 400 | Invalid file format or options |
| 401 | Missing or invalid API key |
| 413 | File too large (max 500MB) |
| 429 | Rate limit exceeded |

---

### Check Job Status

Get the current status and progress of a processing job.

```
GET /status/{job_id}
```

**Authentication:** Required

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `job_id` | UUID | Job ID from submit response |

**Example Request:**
```bash
curl https://api.example.com/status/550e8400-e29b-41d4-a716-446655440000 \
  -H "X-API-Key: sk-sales-xxxxxxxxxxxxx"
```

**Response (Processing):**
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "processing",
  "progress": 45,
  "stage": "transcription",
  "created_at": "2025-01-08T12:00:00Z",
  "started_at": "2025-01-08T12:00:05Z"
}
```

**Response (Completed):**
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "completed",
  "progress": 100,
  "stage": "completed",
  "created_at": "2025-01-08T12:00:00Z",
  "started_at": "2025-01-08T12:00:05Z",
  "completed_at": "2025-01-08T12:03:25Z",
  "processing_time_seconds": 200
}
```

**Response (Failed):**
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "failed",
  "error_message": "Audio file is corrupted or unreadable"
}
```

**Status Values:**

| Status | Description |
|--------|-------------|
| `queued` | Job waiting in queue |
| `processing` | Job being processed |
| `completed` | Job finished successfully |
| `failed` | Job failed with error |

**Stage Values:**

| Stage | Progress | Description |
|-------|----------|-------------|
| `initializing` | 0-5% | Loading models |
| `loading_models` | 5-10% | Model initialization |
| `transcription` | 10-70% | Audio transcription |
| `transcription_complete` | 70% | Transcription done |
| `merging` | 75-85% | Merging transcripts |
| `merging_complete` | 85% | Merge done |
| `auditing` | 90-95% | Running audit |
| `completed` | 100% | All done |

---

### Get Job Results

Retrieve the full results of a completed job.

```
GET /result/{job_id}
```

**Authentication:** Required

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `job_id` | UUID | Job ID from submit response |

**Example Request:**
```bash
curl https://api.example.com/result/550e8400-e29b-41d4-a716-446655440000 \
  -H "X-API-Key: sk-sales-xxxxxxxxxxxxx"
```

**Success Response (200 OK):**
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "completed",
  "processing_time_seconds": 200,
  "result": {
    "transcription": {
      "merged_transcript": "[00:00] Counselor: Hello, welcome to our service.\n[00:05] Caller: Hi, I wanted to know about your courses.\n[00:12] Counselor: Sure! We have comprehensive courses...",
      "whisper_v3_raw": "Hello, welcome to our service. Hi, I wanted to know...",
      "hindi2hinglish_raw": "Hello, welcome to our service. Hi, mujhe jaanna tha...",
      "audio_duration_seconds": 1202.5
    },
    "metadata": {
      "preprocessing_applied": true,
      "diarization_applied": true,
      "speaker_count": 2,
      "speaker_stats": {
        "SPEAKER_00": {
          "total_duration": 650.2,
          "avg_rms_db": -18.5,
          "is_quiet_speaker": false
        },
        "SPEAKER_01": {
          "total_duration": 520.8,
          "avg_rms_db": -24.2,
          "is_quiet_speaker": true
        }
      }
    },
    "audit": {
      "razt": {
        "has_zt_violation": false,
        "has_ra_violation": false,
        "zt_violations": [],
        "ra_violations": [],
        "summary": "No compliance violations detected"
      },
      "quality": {
        "total_score": 82,
        "grade": "B",
        "markdown_count": 3,
        "parameters": {
          "call_opening": {"score": 4, "max": 5, "feedback": "Good greeting"},
          "probing": {"score": 7, "max": 10, "feedback": "Could ask more questions"},
          "need_generation": {"score": 8, "max": 10, "feedback": "Well established need"},
          "features_benefits": {"score": 9, "max": 10, "feedback": "Excellent explanation"},
          "objection_handling": {"score": 6, "max": 10, "feedback": "Needs improvement"},
          "closing": {"score": 7, "max": 10, "feedback": "Good but could be stronger"}
        },
        "strengths": [
          "Excellent product knowledge",
          "Clear communication",
          "Professional tone"
        ],
        "improvements": [
          "Ask more probing questions",
          "Handle objections more effectively",
          "Create more urgency in closing"
        ]
      },
      "disposition_verification": {
        "marked_disposition": "Interested",
        "marked_sub_disposition": "Hot Lead",
        "actual_disposition": "Interested",
        "actual_sub_disposition": "Hot Lead",
        "disposition_correct": true,
        "sub_disposition_correct": true,
        "score": 4,
        "max_score": 4
      },
      "overall_recommendation": "Pass",
      "recommendation_reason": "Score 82/100 with no compliance violations"
    }
  }
}
```

**Error Response (Job Not Complete):**
```json
{
  "detail": "Job not yet completed. Current status: processing"
}
```

---

## Data Models

### Transcription Result

```typescript
interface TranscriptionResult {
  merged_transcript: string;      // Speaker-labeled transcript with timestamps
  whisper_v3_raw: string;         // Raw Whisper V3 output
  hindi2hinglish_raw: string;     // Raw Hindi2Hinglish output
  audio_duration_seconds: number; // Audio length in seconds
}
```

### Audit Result

```typescript
interface AuditResult {
  razt: {
    has_zt_violation: boolean;    // Zero Tolerance violation found
    has_ra_violation: boolean;    // Red Alert violation found
    zt_violations: Violation[];   // List of ZT violations
    ra_violations: Violation[];   // List of RA violations
    summary: string;              // Human-readable summary
  };
  quality: {
    total_score: number;          // Score out of 100
    grade: string;                // A, B, C, D, or F
    markdown_count: number;       // Number of markdown deductions
    parameters: Record<string, ParameterScore>;
    strengths: string[];          // List of strengths
    improvements: string[];       // Areas for improvement
  };
  disposition_verification?: {
    marked_disposition: string;
    actual_disposition: string;
    disposition_correct: boolean;
    score: number;
    max_score: number;
  };
  overall_recommendation: string; // Pass, Coaching Required, or Fail
  recommendation_reason: string;
}
```

### RAZT Violation Types

**Zero Tolerance (ZT) - Immediate Action Required:**
- Financial Fraud / Proxy Payment
- Profanity & Abusive Language
- Misbehaviour with Customer
- Discriminatory Comments
- Sharing Confidential Information

**Red Alert (RA) - Warning Required:**
- Mis-selling / False Promises
- Argumentative Behaviour
- Dead Air / Long Silence
- Call Avoidance
- Attribution Malpractice
- Unprofessional Conduct
- Incomplete Information
- Pressure Tactics

### Quality Score Parameters

| Parameter | Max Score | Description |
|-----------|-----------|-------------|
| Call Opening | 5 | Professional greeting and introduction |
| Probing | 10 | Asking relevant questions |
| Need Generation | 10 | Establishing customer need |
| Features & Benefits | 10 | Product/service explanation |
| Educator Credibility | 5 | Building trust and authority |
| EMI/Payment Handling | 5 | Payment discussion |
| Objection Handling | 10 | Addressing concerns |
| Urgency Creation | 10 | Creating buying motivation |
| Communication Quality | 10 | Clarity and professionalism |
| Enthusiasm | 5 | Energy and engagement |
| Closing | 10 | Call conclusion effectiveness |
| Disposition Accuracy | 4 | Correct disposition marking |
| **Total** | **100** | |

### Grading Scale

| Grade | Score Range | Recommendation |
|-------|-------------|----------------|
| A | 90-100 | Pass |
| B | 75-89 | Pass |
| C | 60-74 | Coaching Required |
| D | 40-59 | Coaching Required |
| F | 0-39 | Fail |

---

## Error Handling

### Error Response Format

```json
{
  "detail": "Human-readable error message"
}
```

### HTTP Status Codes

| Code | Meaning |
|------|---------|
| 200 | Success |
| 202 | Accepted (job queued) |
| 400 | Bad Request (invalid input) |
| 401 | Unauthorized (invalid API key) |
| 403 | Forbidden (access denied) |
| 404 | Not Found (job doesn't exist) |
| 413 | Payload Too Large (file > 500MB) |
| 429 | Too Many Requests (rate limited) |
| 500 | Internal Server Error |

### Rate Limit Response

```json
{
  "detail": "Rate limit exceeded. Please slow down.",
  "retry_after": 45
}
```

The `Retry-After` header indicates seconds to wait before retrying.

---

## Webhooks (Coming Soon)

Configure webhook URLs to receive notifications when jobs complete:

```json
{
  "event": "job.completed",
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "completed",
  "timestamp": "2025-01-08T12:03:25Z"
}
```

---

## SDK Examples

### Python

```python
import requests

API_KEY = "sk-sales-xxxxxxxxxxxxx"
BASE_URL = "https://api.example.com"

headers = {"X-API-Key": API_KEY}

# Submit job
with open("call.wav", "rb") as f:
    response = requests.post(
        f"{BASE_URL}/process",
        headers=headers,
        files={"file": f},
        data={
            "options": '{"run_audit": true}',
            "metadata": '{"disposition": "Interested"}'
        }
    )
job_id = response.json()["job_id"]

# Poll for completion
import time
while True:
    status = requests.get(
        f"{BASE_URL}/status/{job_id}",
        headers=headers
    ).json()

    if status["status"] == "completed":
        break
    elif status["status"] == "failed":
        raise Exception(status["error_message"])

    time.sleep(5)

# Get results
result = requests.get(
    f"{BASE_URL}/result/{job_id}",
    headers=headers
).json()

print(result["result"]["transcription"]["merged_transcript"])
print(f"Quality Score: {result['result']['audit']['quality']['total_score']}/100")
```

### JavaScript/Node.js

```javascript
const FormData = require('form-data');
const fs = require('fs');
const axios = require('axios');

const API_KEY = 'sk-sales-xxxxxxxxxxxxx';
const BASE_URL = 'https://api.example.com';

const headers = { 'X-API-Key': API_KEY };

async function processAudio(filePath) {
  // Submit job
  const form = new FormData();
  form.append('file', fs.createReadStream(filePath));
  form.append('options', JSON.stringify({ run_audit: true }));

  const submitResponse = await axios.post(
    `${BASE_URL}/process`,
    form,
    { headers: { ...headers, ...form.getHeaders() } }
  );

  const jobId = submitResponse.data.job_id;

  // Poll for completion
  while (true) {
    const statusResponse = await axios.get(
      `${BASE_URL}/status/${jobId}`,
      { headers }
    );

    if (statusResponse.data.status === 'completed') {
      break;
    } else if (statusResponse.data.status === 'failed') {
      throw new Error(statusResponse.data.error_message);
    }

    await new Promise(resolve => setTimeout(resolve, 5000));
  }

  // Get results
  const resultResponse = await axios.get(
    `${BASE_URL}/result/${jobId}`,
    { headers }
  );

  return resultResponse.data.result;
}

processAudio('call.wav').then(result => {
  console.log(result.transcription.merged_transcript);
  console.log(`Quality Score: ${result.audit.quality.total_score}/100`);
});
```

### cURL

```bash
#!/bin/bash

API_KEY="sk-sales-xxxxxxxxxxxxx"
BASE_URL="https://api.example.com"

# Submit job
JOB_ID=$(curl -s -X POST "$BASE_URL/process" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@call.wav" \
  -F 'options={"run_audit": true}' | jq -r '.job_id')

echo "Job submitted: $JOB_ID"

# Poll for completion
while true; do
  STATUS=$(curl -s "$BASE_URL/status/$JOB_ID" \
    -H "X-API-Key: $API_KEY" | jq -r '.status')

  echo "Status: $STATUS"

  if [ "$STATUS" = "completed" ]; then
    break
  elif [ "$STATUS" = "failed" ]; then
    echo "Job failed!"
    exit 1
  fi

  sleep 5
done

# Get results
curl -s "$BASE_URL/result/$JOB_ID" \
  -H "X-API-Key: $API_KEY" | jq '.result'
```

---

## Best Practices

### Audio Quality

- **Sample Rate**: 16kHz mono recommended
- **Format**: WAV for best quality, MP3 for smaller files
- **Duration**: 1-60 minutes optimal
- **Noise**: Minimize background noise when possible

### API Usage

- **Polling**: Check status every 5-10 seconds
- **Timeouts**: Set client timeout to at least 30 seconds
- **Retries**: Implement exponential backoff for rate limits
- **Caching**: Cache results by job_id to avoid duplicate fetches

### Error Handling

- Always check HTTP status codes
- Parse error messages for user feedback
- Log job_id for support requests
- Handle rate limits gracefully

---

## Changelog

### v1.0.0 (2025-01-08)
- Initial release
- Dual-model transcription
- RAZT compliance audit
- Quality scorecard
- Redis-backed rate limiting
- Alembic migrations

---

## Support

- **Email**: api-support@your-domain.com
- **Documentation**: https://docs.your-domain.com
- **Status Page**: https://status.your-domain.com
