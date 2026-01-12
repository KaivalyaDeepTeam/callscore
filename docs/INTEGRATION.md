# Sales AI Assistant - Integration Guide

Step-by-step guide for integrating the Sales AI Assistant API into your application.

## Overview

The integration typically follows this flow:

```
┌──────────────┐     ┌─────────────────┐     ┌──────────────┐
│ Your Server  │────>│  Sales AI API   │────>│  Your Server │
│ (Upload)     │     │  (Processing)   │     │  (Webhook)   │
└──────────────┘     └─────────────────┘     └──────────────┘
       │                    │                       │
       │  POST /process     │                       │
       │  ─────────────>    │                       │
       │  {job_id}          │                       │
       │  <─────────────    │                       │
       │                    │                       │
       │  GET /status       │                       │
       │  ─────────────>    │                       │
       │  {progress: 50%}   │                       │
       │  <─────────────    │                       │
       │                    │                       │
       │  GET /result       │                       │
       │  ─────────────>    │                       │
       │  {transcript, audit}                       │
       │  <─────────────    │                       │
       │                    │                       │
       └────────────────────┴───────────────────────┘
```

## Step 1: Environment Setup

Store your API key securely:

```bash
# .env file
SALES_AI_API_KEY=sk-sales-xxxxxxxxxxxxx
SALES_AI_BASE_URL=https://api.example.com
```

## Step 2: Create API Client

### Python Client

```python
# sales_ai_client.py

import os
import time
import requests
from typing import Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class TranscriptionResult:
    merged_transcript: str
    audio_duration: float
    whisper_v3_raw: str
    hindi2hinglish_raw: str


@dataclass
class AuditResult:
    total_score: int
    grade: str
    has_violations: bool
    recommendation: str
    strengths: list
    improvements: list


@dataclass
class ProcessingResult:
    job_id: str
    transcription: TranscriptionResult
    audit: Optional[AuditResult]
    processing_time: float


class SalesAIClient:
    """Client for Sales AI Assistant API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 30
    ):
        self.api_key = api_key or os.getenv("SALES_AI_API_KEY")
        self.base_url = (base_url or os.getenv("SALES_AI_BASE_URL", "")).rstrip("/")
        self.timeout = timeout

        if not self.api_key:
            raise ValueError("API key required. Set SALES_AI_API_KEY env var or pass api_key.")
        if not self.base_url:
            raise ValueError("Base URL required. Set SALES_AI_BASE_URL env var or pass base_url.")

    @property
    def _headers(self) -> Dict[str, str]:
        return {"X-API-Key": self.api_key}

    def health_check(self) -> Dict[str, str]:
        """Check API health status."""
        response = requests.get(
            f"{self.base_url}/health",
            timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()

    def submit_audio(
        self,
        file_path: str,
        run_audit: bool = True,
        audit_model: str = "o1",
        merge_model: str = "gpt-4o",
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Submit audio file for processing.

        Args:
            file_path: Path to audio file
            run_audit: Enable RAZT + Quality audit
            audit_model: Model for auditing (o1, gpt-4o, gpt-5.2)
            merge_model: Model for merging (gpt-4o, gpt-5.2, o1)
            metadata: Optional call metadata for disposition verification

        Returns:
            Job ID string
        """
        import json

        options = {
            "run_audit": run_audit,
            "audit_model": audit_model,
            "merge_model": merge_model
        }

        with open(file_path, "rb") as f:
            files = {"file": f}
            data = {"options": json.dumps(options)}

            if metadata:
                data["metadata"] = json.dumps(metadata)

            response = requests.post(
                f"{self.base_url}/process",
                headers=self._headers,
                files=files,
                data=data,
                timeout=self.timeout
            )

        response.raise_for_status()
        return response.json()["job_id"]

    def get_status(self, job_id: str) -> Dict[str, Any]:
        """Get job status."""
        response = requests.get(
            f"{self.base_url}/status/{job_id}",
            headers=self._headers,
            timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()

    def get_result(self, job_id: str) -> Dict[str, Any]:
        """Get job results."""
        response = requests.get(
            f"{self.base_url}/result/{job_id}",
            headers=self._headers,
            timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()

    def wait_for_completion(
        self,
        job_id: str,
        poll_interval: int = 5,
        max_wait: int = 1800,
        on_progress: Optional[callable] = None
    ) -> Dict[str, Any]:
        """
        Wait for job to complete.

        Args:
            job_id: Job ID to wait for
            poll_interval: Seconds between status checks
            max_wait: Maximum seconds to wait
            on_progress: Optional callback(status_dict) for progress updates

        Returns:
            Final status dict

        Raises:
            TimeoutError: If max_wait exceeded
            RuntimeError: If job failed
        """
        start_time = time.time()

        while True:
            status = self.get_status(job_id)

            if on_progress:
                on_progress(status)

            if status["status"] == "completed":
                return status
            elif status["status"] == "failed":
                raise RuntimeError(f"Job failed: {status.get('error_message', 'Unknown error')}")

            elapsed = time.time() - start_time
            if elapsed > max_wait:
                raise TimeoutError(f"Job {job_id} did not complete within {max_wait} seconds")

            time.sleep(poll_interval)

    def process_audio(
        self,
        file_path: str,
        run_audit: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
        on_progress: Optional[callable] = None
    ) -> ProcessingResult:
        """
        Complete workflow: submit, wait, and return results.

        Args:
            file_path: Path to audio file
            run_audit: Enable audit
            metadata: Call metadata
            on_progress: Progress callback

        Returns:
            ProcessingResult with transcription and audit
        """
        # Submit
        job_id = self.submit_audio(
            file_path,
            run_audit=run_audit,
            metadata=metadata
        )

        # Wait
        self.wait_for_completion(job_id, on_progress=on_progress)

        # Get results
        result = self.get_result(job_id)
        data = result["result"]

        # Parse transcription
        transcription = TranscriptionResult(
            merged_transcript=data["transcription"]["merged_transcript"],
            audio_duration=data["transcription"].get("audio_duration_seconds", 0),
            whisper_v3_raw=data["transcription"]["whisper_v3_raw"],
            hindi2hinglish_raw=data["transcription"]["hindi2hinglish_raw"]
        )

        # Parse audit (if available)
        audit = None
        if "audit" in data:
            audit_data = data["audit"]
            audit = AuditResult(
                total_score=audit_data["quality"]["total_score"],
                grade=audit_data["quality"]["grade"],
                has_violations=(
                    audit_data["razt"]["has_zt_violation"] or
                    audit_data["razt"]["has_ra_violation"]
                ),
                recommendation=audit_data["overall_recommendation"],
                strengths=audit_data["quality"].get("strengths", []),
                improvements=audit_data["quality"].get("improvements", [])
            )

        return ProcessingResult(
            job_id=job_id,
            transcription=transcription,
            audit=audit,
            processing_time=result.get("processing_time_seconds", 0)
        )


# Usage example
if __name__ == "__main__":
    client = SalesAIClient()

    # Health check
    print("API Health:", client.health_check())

    # Process audio with progress tracking
    def progress_callback(status):
        print(f"Progress: {status.get('progress', 0)}% - {status.get('stage', 'unknown')}")

    result = client.process_audio(
        "call_recording.wav",
        run_audit=True,
        metadata={"disposition": "Interested"},
        on_progress=progress_callback
    )

    print(f"\nTranscript:\n{result.transcription.merged_transcript[:500]}...")
    print(f"\nAudio Duration: {result.transcription.audio_duration:.1f}s")

    if result.audit:
        print(f"\nQuality Score: {result.audit.total_score}/100 ({result.audit.grade})")
        print(f"Recommendation: {result.audit.recommendation}")
        print(f"Violations: {'Yes' if result.audit.has_violations else 'No'}")
```

### JavaScript/TypeScript Client

```typescript
// salesAIClient.ts

interface TranscriptionResult {
  mergedTranscript: string;
  audioDuration: number;
  whisperV3Raw: string;
  hindi2HinglishRaw: string;
}

interface AuditResult {
  totalScore: number;
  grade: string;
  hasViolations: boolean;
  recommendation: string;
  strengths: string[];
  improvements: string[];
}

interface ProcessingResult {
  jobId: string;
  transcription: TranscriptionResult;
  audit?: AuditResult;
  processingTime: number;
}

interface JobStatus {
  job_id: string;
  status: 'queued' | 'processing' | 'completed' | 'failed';
  progress?: number;
  stage?: string;
  error_message?: string;
}

interface ProcessOptions {
  runAudit?: boolean;
  auditModel?: string;
  mergeModel?: string;
  metadata?: Record<string, any>;
  onProgress?: (status: JobStatus) => void;
}

class SalesAIClient {
  private apiKey: string;
  private baseUrl: string;

  constructor(apiKey?: string, baseUrl?: string) {
    this.apiKey = apiKey || process.env.SALES_AI_API_KEY || '';
    this.baseUrl = (baseUrl || process.env.SALES_AI_BASE_URL || '').replace(/\/$/, '');

    if (!this.apiKey) {
      throw new Error('API key required');
    }
    if (!this.baseUrl) {
      throw new Error('Base URL required');
    }
  }

  private get headers(): Record<string, string> {
    return { 'X-API-Key': this.apiKey };
  }

  async healthCheck(): Promise<Record<string, string>> {
    const response = await fetch(`${this.baseUrl}/health`);
    if (!response.ok) throw new Error(`Health check failed: ${response.status}`);
    return response.json();
  }

  async submitAudio(
    file: File | Blob,
    filename: string,
    options: ProcessOptions = {}
  ): Promise<string> {
    const formData = new FormData();
    formData.append('file', file, filename);

    formData.append('options', JSON.stringify({
      run_audit: options.runAudit ?? true,
      audit_model: options.auditModel ?? 'o1',
      merge_model: options.mergeModel ?? 'gpt-4o'
    }));

    if (options.metadata) {
      formData.append('metadata', JSON.stringify(options.metadata));
    }

    const response = await fetch(`${this.baseUrl}/process`, {
      method: 'POST',
      headers: this.headers,
      body: formData
    });

    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.detail || `Submit failed: ${response.status}`);
    }

    const data = await response.json();
    return data.job_id;
  }

  async getStatus(jobId: string): Promise<JobStatus> {
    const response = await fetch(`${this.baseUrl}/status/${jobId}`, {
      headers: this.headers
    });

    if (!response.ok) {
      throw new Error(`Status check failed: ${response.status}`);
    }

    return response.json();
  }

  async getResult(jobId: string): Promise<any> {
    const response = await fetch(`${this.baseUrl}/result/${jobId}`, {
      headers: this.headers
    });

    if (!response.ok) {
      throw new Error(`Get result failed: ${response.status}`);
    }

    return response.json();
  }

  async waitForCompletion(
    jobId: string,
    pollInterval: number = 5000,
    maxWait: number = 1800000,
    onProgress?: (status: JobStatus) => void
  ): Promise<JobStatus> {
    const startTime = Date.now();

    while (true) {
      const status = await this.getStatus(jobId);

      if (onProgress) {
        onProgress(status);
      }

      if (status.status === 'completed') {
        return status;
      }

      if (status.status === 'failed') {
        throw new Error(`Job failed: ${status.error_message || 'Unknown error'}`);
      }

      if (Date.now() - startTime > maxWait) {
        throw new Error(`Timeout waiting for job ${jobId}`);
      }

      await new Promise(resolve => setTimeout(resolve, pollInterval));
    }
  }

  async processAudio(
    file: File | Blob,
    filename: string,
    options: ProcessOptions = {}
  ): Promise<ProcessingResult> {
    // Submit
    const jobId = await this.submitAudio(file, filename, options);

    // Wait
    await this.waitForCompletion(jobId, 5000, 1800000, options.onProgress);

    // Get results
    const result = await this.getResult(jobId);
    const data = result.result;

    // Parse response
    const transcription: TranscriptionResult = {
      mergedTranscript: data.transcription.merged_transcript,
      audioDuration: data.transcription.audio_duration_seconds || 0,
      whisperV3Raw: data.transcription.whisper_v3_raw,
      hindi2HinglishRaw: data.transcription.hindi2hinglish_raw
    };

    let audit: AuditResult | undefined;
    if (data.audit) {
      audit = {
        totalScore: data.audit.quality.total_score,
        grade: data.audit.quality.grade,
        hasViolations: data.audit.razt.has_zt_violation || data.audit.razt.has_ra_violation,
        recommendation: data.audit.overall_recommendation,
        strengths: data.audit.quality.strengths || [],
        improvements: data.audit.quality.improvements || []
      };
    }

    return {
      jobId,
      transcription,
      audit,
      processingTime: result.processing_time_seconds || 0
    };
  }
}

// Usage example
async function main() {
  const client = new SalesAIClient('sk-sales-xxxxx', 'https://api.example.com');

  // Health check
  console.log('API Health:', await client.healthCheck());

  // Process audio (from file input)
  const fileInput = document.getElementById('audioFile') as HTMLInputElement;
  const file = fileInput.files?.[0];

  if (file) {
    const result = await client.processAudio(file, file.name, {
      runAudit: true,
      metadata: { disposition: 'Interested' },
      onProgress: (status) => {
        console.log(`Progress: ${status.progress}% - ${status.stage}`);
      }
    });

    console.log('Transcript:', result.transcription.mergedTranscript);
    console.log('Score:', result.audit?.totalScore);
  }
}

export { SalesAIClient, ProcessingResult, TranscriptionResult, AuditResult };
```

## Step 3: Handle Results

### Storing Transcripts

```python
# Example: Save to database
def save_call_record(result: ProcessingResult, call_id: str):
    db.calls.update_one(
        {"_id": call_id},
        {
            "$set": {
                "transcript": result.transcription.merged_transcript,
                "duration": result.transcription.audio_duration,
                "quality_score": result.audit.total_score if result.audit else None,
                "grade": result.audit.grade if result.audit else None,
                "has_violations": result.audit.has_violations if result.audit else False,
                "recommendation": result.audit.recommendation if result.audit else None,
                "processed_at": datetime.utcnow()
            }
        }
    )
```

### Displaying Results

```html
<!-- Example: Display in UI -->
<div class="call-result">
  <h3>Call Transcript</h3>
  <pre id="transcript"></pre>

  <h3>Quality Score</h3>
  <div class="score-card">
    <div class="score" id="score">--/100</div>
    <div class="grade" id="grade">-</div>
  </div>

  <h3>Recommendation</h3>
  <div id="recommendation" class="badge"></div>

  <h3>Areas for Improvement</h3>
  <ul id="improvements"></ul>
</div>

<script>
  function displayResult(result) {
    document.getElementById('transcript').textContent =
      result.transcription.mergedTranscript;

    if (result.audit) {
      document.getElementById('score').textContent =
        `${result.audit.totalScore}/100`;
      document.getElementById('grade').textContent =
        result.audit.grade;
      document.getElementById('recommendation').textContent =
        result.audit.recommendation;

      const improvementsList = document.getElementById('improvements');
      improvementsList.innerHTML = result.audit.improvements
        .map(i => `<li>${i}</li>`)
        .join('');
    }
  }
</script>
```

## Step 4: Error Handling

```python
from requests.exceptions import HTTPError, Timeout, ConnectionError

def process_with_retry(client, file_path, max_retries=3):
    """Process audio with automatic retry on transient errors."""

    for attempt in range(max_retries):
        try:
            return client.process_audio(file_path)

        except HTTPError as e:
            if e.response.status_code == 429:
                # Rate limited - wait and retry
                retry_after = int(e.response.headers.get('Retry-After', 60))
                print(f"Rate limited. Waiting {retry_after}s...")
                time.sleep(retry_after)
                continue

            elif e.response.status_code >= 500:
                # Server error - retry with backoff
                wait_time = 2 ** attempt * 10
                print(f"Server error. Retrying in {wait_time}s...")
                time.sleep(wait_time)
                continue

            else:
                # Client error - don't retry
                raise

        except (Timeout, ConnectionError) as e:
            # Network error - retry with backoff
            wait_time = 2 ** attempt * 5
            print(f"Network error: {e}. Retrying in {wait_time}s...")
            time.sleep(wait_time)
            continue

    raise Exception(f"Failed after {max_retries} attempts")
```

## Step 5: Batch Processing

```python
import concurrent.futures
from pathlib import Path

def process_batch(client, audio_files, max_concurrent=5):
    """Process multiple audio files concurrently."""

    results = {}
    errors = {}

    def process_one(file_path):
        try:
            result = client.process_audio(str(file_path))
            return file_path, result, None
        except Exception as e:
            return file_path, None, str(e)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrent) as executor:
        futures = {
            executor.submit(process_one, f): f
            for f in audio_files
        }

        for future in concurrent.futures.as_completed(futures):
            file_path, result, error = future.result()

            if error:
                errors[str(file_path)] = error
                print(f"Failed: {file_path} - {error}")
            else:
                results[str(file_path)] = result
                print(f"Completed: {file_path} - Score: {result.audit.total_score if result.audit else 'N/A'}")

    return results, errors


# Usage
client = SalesAIClient()
audio_files = list(Path("./calls").glob("*.wav"))
results, errors = process_batch(client, audio_files)

print(f"\nProcessed: {len(results)}, Failed: {len(errors)}")
```

## Common Integration Patterns

### Pattern 1: Async Upload with Webhook

```python
# Your server receives webhook when processing completes
@app.post("/webhook/sales-ai")
async def handle_webhook(request: Request):
    data = await request.json()

    if data["event"] == "job.completed":
        job_id = data["job_id"]
        # Fetch full results
        result = sales_ai_client.get_result(job_id)
        # Update your database
        await update_call_record(job_id, result)

    return {"status": "ok"}
```

### Pattern 2: Real-time Progress Updates

```javascript
// WebSocket to your frontend
async function processWithLiveUpdates(file, ws) {
  const jobId = await client.submitAudio(file, file.name);

  ws.send(JSON.stringify({ type: 'started', jobId }));

  await client.waitForCompletion(jobId, 3000, 1800000, (status) => {
    ws.send(JSON.stringify({
      type: 'progress',
      jobId,
      progress: status.progress,
      stage: status.stage
    }));
  });

  const result = await client.getResult(jobId);
  ws.send(JSON.stringify({ type: 'completed', jobId, result }));
}
```

### Pattern 3: Quality Dashboard

```python
# Aggregate quality metrics
def get_quality_dashboard(date_range):
    calls = db.calls.find({
        "processed_at": {"$gte": date_range.start, "$lte": date_range.end}
    })

    metrics = {
        "total_calls": 0,
        "avg_score": 0,
        "violations": 0,
        "by_grade": {"A": 0, "B": 0, "C": 0, "D": 0, "F": 0},
        "common_improvements": {}
    }

    scores = []
    for call in calls:
        metrics["total_calls"] += 1

        if call.get("quality_score"):
            scores.append(call["quality_score"])
            metrics["by_grade"][call["grade"]] += 1

        if call.get("has_violations"):
            metrics["violations"] += 1

    metrics["avg_score"] = sum(scores) / len(scores) if scores else 0

    return metrics
```

## Troubleshooting

### Common Issues

| Issue | Cause | Solution |
|-------|-------|----------|
| 401 Unauthorized | Invalid API key | Check API key is correct |
| 413 Payload Too Large | File > 500MB | Compress or split audio |
| 429 Too Many Requests | Rate limited | Implement backoff/retry |
| Job stuck in "processing" | Worker issue | Contact support |
| Low quality score | Audio quality | Improve recording setup |

### Debug Mode

```python
# Enable debug logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Log all requests
import http.client
http.client.HTTPConnection.debuglevel = 1
```

## Support

- **Email**: api-support@your-domain.com
- **Slack**: #sales-ai-support
- **Documentation**: https://docs.your-domain.com
