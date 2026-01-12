# CallScore

**Open Source Sales Call Scoring & Quality Audit Platform**

CallScore is a production-ready platform for audio transcription and sales call quality auditing. It supports multilingual audio with speaker diarization, dual-model transcription, and automated compliance auditing.

## Features

- **Dual-Model Transcription**: Uses two Whisper models for maximum accuracy on multilingual content (Hindi/Hinglish optimized, adaptable to other languages)
- **Speaker Diarization**: Automatic speaker identification using pyannote-audio (Caller vs Sales Rep)
- **Audio Preprocessing**: Advanced noise reduction, volume normalization, and quiet speaker boosting
- **Sales Call Audit**: Automated RAZT compliance detection and 21-parameter quality scoring (100 points)
- **Async Processing**: Queue-based architecture using Celery + Redis for handling large audio files
- **Secure API**: API key authentication, rate limiting, and security headers
- **Industry-Agnostic**: Fully customizable for any sales team or industry

## Quick Start

### Prerequisites

- Python 3.10+
- PostgreSQL 15+
- Redis 7+
- GPU recommended (NVIDIA CUDA or Apple Silicon MPS)
- HuggingFace token (for pyannote speaker diarization)

### Installation

```bash
# Clone the repository
git clone https://github.com/your-org/callscore.git
cd callscore

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt -r requirements-api.txt

# Install pyannote for speaker diarization (optional but recommended)
pip install pyannote-audio

# Download AI models (one-time, ~4.5GB)
python main.py --download-models
```

### Configuration

```bash
# Copy environment template
cp .env.example .env
```

Edit `.env` with your configuration:

```bash
# Required
OPENAI_API_KEY=sk-your-openai-api-key
DATABASE_URL=postgresql+asyncpg://user:password@localhost:5432/callscore
REDIS_URL=redis://localhost:6379/0
CELERY_BROKER_URL=redis://localhost:6379/0
CELERY_RESULT_BACKEND=redis://localhost:6379/1

# Speaker Diarization (Recommended)
HF_TOKEN=hf_your-huggingface-token

# Optional
CORS_ORIGINS=https://your-app.com,https://admin.your-app.com
DEBUG=false
```

### HuggingFace Token Setup (for pyannote)

1. Get token at: https://huggingface.co/settings/tokens
2. Accept model terms at:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
3. Add token to `.env` file

### Database Setup

```bash
# Run database migrations
alembic upgrade head
```

### Start Services

**Terminal 1 - API Server:**
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**Terminal 2 - Celery Worker:**
```bash
celery -A worker.celery_app worker -Q audio_processing -c 1 -l INFO
```

**Terminal 3 - Redis (if not running as service):**
```bash
redis-server
```

### Generate API Key

```bash
python scripts/create_api_key.py create --name "Client Name"
# Output: sk-callscore-xxxxxxxxxxxxx (save this!)
```

## CLI Usage

CallScore also includes a powerful CLI for local processing:

```bash
# Process a single audio file
python main.py --file call.wav

# Process with quality audit
python main.py --file call.wav --audit

# Process entire directory
python main.py --dir ./calls/ --output ./results/

# Record and process from microphone
python main.py --record --process

# Use specific device (mps for Mac, cuda for NVIDIA)
python main.py --file call.wav --device mps
```

## API Usage

See [CLIENT_API_DOCUMENTATION.md](CLIENT_API_DOCUMENTATION.md) for complete API reference.

### Quick Example

```bash
# 1. Submit audio for processing
curl -X POST https://your-api-url/process \
  -H "X-API-Key: sk-callscore-xxxxxxxxxxxxx" \
  -F "file=@call.wav" \
  -F 'options={"run_audit": true}' \
  -F 'metadata={"owner_email": "rep@example.com", "call_type": "outbound"}'

# Response: {"job_id": "550e8400-...", "status": "queued"}

# 2. Check status
curl https://your-api-url/status/550e8400-... \
  -H "X-API-Key: sk-callscore-xxxxxxxxxxxxx"

# 3. Get results (after status is "completed")
curl https://your-api-url/result/550e8400-... \
  -H "X-API-Key: sk-callscore-xxxxxxxxxxxxx"
```

### Response Structure

```json
{
  "job_id": "...",
  "status": "completed",
  "processing_time_seconds": 356.9,
  "transcription": {
    "merged_transcript": "[00:00] Assigned Counselor: Hello...",
    "audio_duration_seconds": 680.5
  },
  "audit": {
    "razt": {
      "has_zt_violation": false,
      "has_ra_violation": false,
      "violations": []
    },
    "quality": {
      "total_score": 70,
      "grade": "C",
      "parameters": [...],
      "strengths": [...],
      "improvements": [...]
    },
    "overall_recommendation": "Coaching Required"
  }
}
```

## Docker Deployment

```bash
cd docker

# Set required environment variables
export OPENAI_API_KEY=sk-your-key
export POSTGRES_PASSWORD=secure-password
export HF_TOKEN=hf_your-token

# Start all services
docker-compose up -d

# View logs
docker-compose logs -f worker
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      CLIENT REQUEST                          │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                       FASTAPI SERVER                         │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │  /process   │  │   /status    │  │     /result      │   │
│  │  (upload)   │  │   (poll)     │  │   (get result)   │   │
│  └──────┬──────┘  └──────────────┘  └──────────────────┘   │
│         │                                                    │
│         ▼                                                    │
│  ┌─────────────────────────────────────────────────────┐   │
│  │              POSTGRESQL (Job Tracking)               │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    REDIS (Job Queue)                         │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     CELERY WORKER                            │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  1. Pyannote Speaker Diarization                     │   │
│  │  2. Audio Preprocessing (noise reduction, AGC)       │   │
│  │  3. Whisper Large V3 Transcription                   │   │
│  │  4. Secondary Model Transcription                    │   │
│  │  5. OpenAI Transcript Merging                        │   │
│  │  6. Quality Audit (21 parameters)                    │   │
│  └─────────────────────────────────────────────────────┘   │
│                         GPU (CUDA/MPS)                       │
└─────────────────────────────────────────────────────────────┘
```

## Quality Scoring

### RAZT (Red Alert / Zero Tolerance) Detection

**Zero Tolerance (ZT)** - Immediate action required:
- Financial fraud / collecting card details
- Profanity & misbehavior with customer
- Argumentative / abrupt call handling

**Red Alert (RA)** - Warning + Penalty:
- Talking ill about company/colleagues
- Mis-selling / incorrect information
- Dead air / blank calls
- Incorrect disposition

### 21 Quality Parameters (100 points total)

| # | Parameter | Points |
|---|-----------|--------|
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

### Grade Scale

| Grade | Score | Recommendation |
|-------|-------|----------------|
| A | 90-100 | Pass |
| B | 80-89 | Pass |
| C | 70-79 | Coaching Required |
| D | 60-69 | Coaching Required |
| F | 0-59 | Fail |

## Customization

CallScore is designed to be industry-agnostic. To customize for your business:

1. **Quality Parameters**: Modify `src/audit/quality_scorer.py` and `src/audit/audit_prompts.py`
2. **Transcription Prompts**: Update `src/merging/prompts.py` with your product terminology
3. **RAZT Categories**: Customize violation categories in `src/audit/razt_detector.py`
4. **Metadata Schema**: Adapt `data/metadata/sample_template.json` to your call data structure

## Supported Audio Formats

- WAV (recommended)
- MP3
- M4A
- OGG
- FLAC
- WebM

Maximum file size: 500MB (configurable)

## Project Structure

```
callscore/
├── api/
│   ├── routers/          # API endpoints
│   ├── services/         # Business logic
│   ├── schemas/          # Pydantic models
│   ├── db/               # Database models
│   └── middleware/       # Security middleware
├── worker/
│   ├── celery_app.py     # Celery configuration
│   ├── tasks.py          # Processing tasks
│   └── sync_db.py        # Sync DB for worker
├── src/
│   ├── transcription/    # Whisper transcription
│   ├── diarization/      # Speaker diarization
│   ├── merging/          # Transcript merging
│   ├── audit/            # Quality auditing
│   └── utils/            # Utilities & config
├── models/               # AI model weights
├── data/                 # Sample data & metadata
├── scripts/              # Utility scripts
├── tests/                # Test suite
└── docker/               # Docker deployment
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

MIT License - see [LICENSE](LICENSE) for details.

## Support

- **Issues**: [GitHub Issues](https://github.com/your-org/callscore/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-org/callscore/discussions)
