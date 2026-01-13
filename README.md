# CallScore

[![CI](https://github.com/KaivalyaDeepTeam/callscore/actions/workflows/ci.yml/badge.svg)](https://github.com/KaivalyaDeepTeam/callscore/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

**Open Source Multilingual Sales Call Scoring & Quality Audit Platform**

CallScore is a production-ready platform for audio transcription and sales call quality auditing. Built with first-class support for **Russian**, **Hindi**, **English**, **Arabic**, **Italian**, and **Spanish** sales calls, featuring speaker diarization, dual-model transcription, and automated compliance auditing.

## Production-Ready Features

- **Circuit Breaker Pattern**: Automatic protection against cascade failures for OpenAI API calls
- **Dependency Injection**: No global state - fully testable and maintainable codebase
- **Connection Pool Monitoring**: Real-time database pool metrics and health checks
- **Result Caching**: File hash-based deduplication prevents duplicate processing
- **API Key Rotation**: Seamless key rotation with configurable grace periods
- **Structured Error Handling**: Hierarchical exception types with full context preservation
- **Redis Fallback**: Graceful degradation to in-memory storage when Redis is unavailable
- **Comprehensive Testing**: 100+ unit and integration tests

## Supported Languages

| Language | Code | Script Support | Romanization |
|----------|------|----------------|--------------|
| **Russian** | `ru` | Cyrillic + Latin | Yes |
| **Hindi** | `hi` | Devanagari + Latin (Hinglish) | Yes |
| **English** | `en` | Latin | N/A |
| **Arabic** | `ar` | Arabic + Latin | Yes |
| **Italian** | `it` | Latin | N/A |
| **Spanish** | `es` | Latin | N/A |

## Features

- **Multilingual Transcription**: Native support for Russian, Hindi, English, Arabic, Italian, and Spanish with automatic language detection
- **Dual-Model Transcription**: Uses Whisper Large V3 with language-specific optimizations for maximum accuracy
- **Script Romanization**: Convert Cyrillic, Devanagari, and Arabic scripts to Latin for easier processing
- **Speaker Diarization**: Automatic speaker identification using pyannote-audio (Caller vs Sales Rep)
- **Audio Preprocessing**: Advanced noise reduction, volume normalization, and quiet speaker boosting
- **Sales Call Audit**: Automated RAZT compliance detection and 21-parameter quality scoring (100 points)
- **Customer Support Audit**: 20-parameter quality scoring with FCR tracking and CSAT prediction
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
git clone https://github.com/KaivalyaDeepTeam/callscore.git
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

# Language Configuration (optional, auto-detected by default)
DEFAULT_LANGUAGE=auto  # Options: auto, ru, hi, en, ar, it, es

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

## Apple Silicon (M1/M2/M3) Setup

CallScore is optimized for Apple Silicon Macs with MPS (Metal Performance Shaders) acceleration.

### M3 Mac Specific Installation

```bash
# Clone and setup
git clone https://github.com/KaivalyaDeepTeam/callscore.git
cd callscore

# Create virtual environment with Python 3.10+
python3 -m venv venv
source venv/bin/activate

# Install PyTorch with MPS support
pip install torch torchvision torchaudio

# Install remaining dependencies
pip install -r requirements.txt -r requirements-api.txt

# Verify MPS is available
python -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"

# Download models (~4.5GB)
python main.py --download-models
```

### Testing Transcription on Apple Silicon

Test transcription for all supported languages using sample audio files:

```bash
# Test with automatic language detection (recommended)
python main.py --file samples/test_call.wav --device mps

# Test Russian transcription
python main.py --file samples/russian_call.wav --language ru --device mps

# Test Hindi/Hinglish with romanization
python main.py --file samples/hindi_call.wav --language hi --romanize --device mps

# Test Arabic with romanization
python main.py --file samples/arabic_call.wav --language ar --romanize --device mps

# Test English
python main.py --file samples/english_call.wav --language en --device mps

# Test Italian
python main.py --file samples/italian_call.wav --language it --device mps

# Test Spanish
python main.py --file samples/spanish_call.wav --language es --device mps

# Full test with audit (requires OpenAI API key)
python main.py --file samples/test_call.wav --device mps --audit
```

### MPS Memory Management

CallScore automatically enables memory-efficient mode on Apple Silicon:

- Sequential model loading (one model at a time)
- Aggressive memory cleanup between models
- MPS cache clearing after inference
- Optimized for 16GB unified memory

For 8GB Macs, add `--memory-efficient` flag:
```bash
python main.py --file call.wav --device mps --memory-efficient
```

### Performance Benchmarks

#### Apple Silicon (MPS)

| Mac Model | Audio Duration | Processing Time | Real-time Factor |
|-----------|---------------|-----------------|------------------|
| M3 Pro (18GB) | 10 min | ~4-5 min | 0.4-0.5x |
| M3 (16GB) | 10 min | ~5-6 min | 0.5-0.6x |
| M2 (8GB) | 10 min | ~8-10 min | 0.8-1.0x |
| M1 (8GB) | 10 min | ~10-12 min | 1.0-1.2x |

#### NVIDIA GPUs (CUDA)

| GPU Model | Audio Duration | Processing Time | Real-time Factor |
|-----------|---------------|-----------------|------------------|
| RTX 4090 | 10 min | ~1-2 min | 0.1-0.2x |
| RTX 3090 | 10 min | ~2-3 min | 0.2-0.3x |
| RTX 3080 | 10 min | ~3-4 min | 0.3-0.4x |
| T4 (Cloud) | 10 min | ~4-5 min | 0.4-0.5x |
| V100 (Cloud) | 10 min | ~3-4 min | 0.3-0.4x |

#### CPU Only

| CPU | Audio Duration | Processing Time | Real-time Factor |
|-----|---------------|-----------------|------------------|
| Intel i9-13900K | 10 min | ~15-20 min | 1.5-2.0x |
| Intel i7-12700K | 10 min | ~20-25 min | 2.0-2.5x |
| AMD Ryzen 9 7950X | 10 min | ~15-18 min | 1.5-1.8x |

*Real-time factor: processing time / audio duration. Lower is better.*

### Generate API Key

```bash
python scripts/create_api_key.py create --name "Client Name"
# Output: sk-callscore-xxxxxxxxxxxxx (save this!)
```

## CLI Usage

CallScore includes a powerful CLI for local processing with language options:

```bash
# Process a single audio file (auto-detect language)
python main.py --file call.wav

# Process Russian sales call
python main.py --file call.wav --language ru

# Process Hindi/Hinglish call with romanization
python main.py --file call.wav --language hi --romanize

# Process Arabic call
python main.py --file call.wav --language ar

# Process Italian call
python main.py --file call.wav --language it

# Process Spanish call
python main.py --file call.wav --language es

# Process English call with quality audit
python main.py --file call.wav --language en --audit

# Process entire directory
python main.py --dir ./calls/ --output ./results/ --language auto

# Use specific device (mps for Mac, cuda for NVIDIA)
python main.py --file call.wav --device mps --language ru
```

## API Usage

See [CLIENT_API_DOCUMENTATION.md](CLIENT_API_DOCUMENTATION.md) for complete API reference.

### Quick Example

```bash
# 1. Submit audio for processing (with language specification)
curl -X POST https://your-api-url/process \
  -H "X-API-Key: sk-callscore-xxxxxxxxxxxxx" \
  -F "file=@call.wav" \
  -F 'options={"run_audit": true, "language": "ru", "romanize": false}' \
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
    "merged_transcript": "[00:00] Assigned Counselor: Здравствуйте...",
    "audio_duration_seconds": 680.5,
    "detected_language": "ru"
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

## Language-Specific Features

### Russian (ru)
- Native Cyrillic script transcription
- Optional romanization (transliteration to Latin)
- Common Russian sales phrases recognition
- Support for formal (Вы) and informal (ты) address

### Hindi (hi)
- Devanagari and Hinglish (Roman) script support
- Code-switching detection (Hindi-English mix)
- Common Hindi sales expressions
- Regional accent handling

### English (en)
- Native English transcription
- Accent-agnostic (US, UK, Indian English, etc.)
- Industry terminology recognition

### Arabic (ar)
- Modern Standard Arabic (MSA) support
- Gulf and Levantine dialect handling
- Right-to-left script with optional romanization
- Common Arabic sales phrases

### Italian (it)
- Native Italian transcription
- Regional accent handling (Northern, Central, Southern)
- Formal (Lei) and informal (tu) address recognition
- Common Italian business expressions

### Spanish (es)
- Native Spanish transcription
- Latin American and European Spanish support
- Formal (Usted) and informal (tú) address recognition
- Regional accent handling across dialects

## Docker Deployment

```bash
cd docker

# Set required environment variables
export OPENAI_API_KEY=sk-your-key
export POSTGRES_PASSWORD=secure-password
export HF_TOKEN=hf_your-token
export DEFAULT_LANGUAGE=auto

# Start all services
docker-compose up -d

# View logs
docker-compose logs -f worker
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      CLIENT REQUEST                          │
│         (Russian/Hindi/English/Arabic/Italian/Spanish)       │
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
│  │  1. Language Detection (auto) or Use Specified       │   │
│  │  2. Pyannote Speaker Diarization                     │   │
│  │  3. Audio Preprocessing (noise reduction, AGC)       │   │
│  │  4. Whisper Large V3 Transcription (multilingual)    │   │
│  │  5. Optional Romanization (Cyrillic/Devanagari/Arabic)│   │
│  │  6. OpenAI Transcript Merging                        │   │
│  │  7. Quality Audit (21 parameters)                    │   │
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

1. **Language Settings**: Configure default language in `config.yaml`
2. **Quality Parameters**: Modify `src/audit/quality_scorer.py` and `src/audit/audit_prompts.py`
3. **Transcription Prompts**: Update `src/merging/prompts.py` with your product terminology
4. **RAZT Categories**: Customize violation categories in `src/audit/razt_detector.py`
5. **Metadata Schema**: Adapt `data/metadata/sample_template.json` to your call data structure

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
│   ├── services/         # Business logic (Redis, Circuit Breaker, Auth)
│   ├── schemas/          # Pydantic models
│   ├── db/               # Database models with pool monitoring
│   ├── middleware/       # Security, logging, metrics
│   └── exceptions.py     # Hierarchical exception types
├── worker/
│   ├── celery_app.py     # Celery configuration
│   ├── tasks.py          # Processing tasks with idempotency
│   └── sync_db.py        # Sync DB for worker
├── src/
│   ├── transcription/    # Whisper transcription (multilingual)
│   ├── diarization/      # Speaker diarization
│   ├── merging/          # Transcript merging
│   ├── audit/            # Quality auditing with circuit breaker
│   └── utils/            # Utilities & config
├── models/               # AI model weights
├── data/                 # Sample data & metadata
├── scripts/              # Utility scripts
├── tests/                # 100+ unit & integration tests
├── docs/                 # Deployment & troubleshooting guides
└── docker/               # Docker deployment
```

## Production Architecture

### Circuit Breaker Pattern

CallScore implements circuit breakers to protect against cascade failures:

```
┌─────────────────────────────────────────────────────────────┐
│                    CIRCUIT BREAKER                          │
│                                                             │
│   CLOSED ──────► OPEN ──────► HALF-OPEN ──────► CLOSED     │
│   (normal)      (blocking)   (testing)        (recovered)  │
│                                                             │
│   - 5 failures → OPEN                                       │
│   - 60s timeout → HALF-OPEN                                 │
│   - 2 successes → CLOSED                                    │
└─────────────────────────────────────────────────────────────┘
```

### Error Handling Hierarchy

```
CallScoreError
├── TranscriptionError
│   ├── ModelLoadError
│   ├── AudioLoadError
│   ├── AudioProcessingError
│   ├── InferenceError
│   └── DiarizationError
├── APIError
│   ├── RateLimitError
│   ├── AuthenticationError
│   └── ValidationError
├── ExternalServiceError
│   ├── OpenAIError
│   ├── CircuitBreakerOpenError
│   └── RedisError
├── ProcessingError
│   ├── JobNotFoundError
│   ├── GPUResourceError
│   └── ProcessingTimeoutError
└── AuditError
    ├── AuditParseError
    └── MergeError
```

### Database Connection Pooling

```python
# Pool metrics available at runtime
{
    "pool_size": 20,
    "checked_in": 18,
    "checked_out": 2,
    "overflow": 0,
    "utilization_percent": 10.0
}
```

### API Key Management

```bash
# Create new API key
python scripts/create_api_key.py create --name "Client Name"

# Rotate API key (24h grace period)
python scripts/create_api_key.py rotate --old-key sk-sales-xxx --grace-hours 24

# Update rate limits
python scripts/create_api_key.py update-limits --key-id xxx --per-minute 20 --per-day 2000

# List all keys
python scripts/create_api_key.py list
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Adding New Language Support

To add support for a new language:

1. Add language code to `config.yaml` under `transcription.supported_languages`
2. Add romanization prompt in `src/transcription/whisper_large_v3.py`
3. Update `src/merging/prompts.py` with language-specific examples
4. Test with sample audio files

## License

MIT License - see [LICENSE](LICENSE) for details.

## Support

- **Issues**: [GitHub Issues](https://github.com/KaivalyaDeepTeam/callscore/issues)
- **Discussions**: [GitHub Discussions](https://github.com/KaivalyaDeepTeam/callscore/discussions)
