# CallScore API Deployment Guide

This guide covers deploying CallScore API to production environments.

## Prerequisites

- Docker and Docker Compose
- PostgreSQL 14+
- Redis 7+
- NVIDIA GPU with CUDA support (for transcription workers)
- 16GB+ RAM recommended
- OpenAI API key

## Environment Configuration

### Required Environment Variables

Create a `.env` file with the following variables:

```bash
# API Settings
DEBUG=false
API_VERSION=1.0.0

# Database (required)
DATABASE_URL=postgresql+asyncpg://user:password@localhost:5432/callscore

# Redis (required for rate limiting and Celery)
REDIS_URL=redis://localhost:6379/0
CELERY_BROKER_URL=redis://localhost:6379/0
CELERY_RESULT_BACKEND=redis://localhost:6379/1

# OpenAI (required)
OPENAI_API_KEY=sk-...

# HuggingFace (required for diarization)
HF_TOKEN=hf_...

# File Storage
UPLOAD_DIR=/data/uploads
MAX_FILE_SIZE_MB=500
FILE_RETENTION_HOURS=24

# Security
CORS_ORIGINS=https://your-frontend.com,https://api.your-domain.com
RATE_LIMIT_PER_MINUTE=60
RATE_LIMIT_PER_DAY=10000
```

### Configuration Validation

The API validates configuration on startup. Invalid configuration will prevent the service from starting. Check logs for validation errors:

```bash
docker logs callscore-api 2>&1 | grep -i "configuration"
```

## Deployment Options

### Option 1: Docker Compose (Recommended)

```bash
# Clone repository
git clone https://github.com/your-org/callscore.git
cd callscore

# Copy and configure environment
cp .env.example .env
# Edit .env with your values

# Start all services
docker-compose up -d

# Check status
docker-compose ps
docker-compose logs -f api
```

### Option 2: Kubernetes

See `k8s/` directory for Kubernetes manifests. Key components:
- API Deployment with HPA
- Worker StatefulSet (GPU nodes)
- Redis StatefulSet
- PostgreSQL (recommend external managed service)
- Ingress with TLS

### Option 3: Manual Installation

```bash
# Install dependencies
pip install -r requirements.txt
pip install -r requirements-api.txt

# Run database migrations
alembic upgrade head

# Start API server
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4

# Start Celery worker (separate terminal/process)
celery -A worker.celery_app worker --loglevel=info --concurrency=1
```

## Database Setup

### Run Migrations

```bash
# Inside container
docker exec -it callscore-api alembic upgrade head

# Or manually
alembic upgrade head
```

### Create Initial API Key

```bash
# Using the CLI tool
python -m api.scripts.create_api_key --name "Production Key" --created-by "admin@company.com"

# Or via Python
from api.services.auth_service import auth_service
from api.db.database import async_session_maker

async with async_session_maker() as db:
    key, record = await auth_service.create_api_key(
        db=db,
        name="Production API Key",
        created_by="admin@company.com",
    )
    print(f"API Key: {key}")
```

## Monitoring

### Health Check

```bash
curl http://localhost:8000/health
```

Response indicates status of all components:
- `healthy`: All systems operational
- `degraded`: Some non-critical components down
- `unhealthy`: Critical components down

### Prometheus Metrics

Metrics are exposed at `/metrics` endpoint:

```bash
curl http://localhost:8000/metrics
```

Key metrics to monitor:
- `callscore_api_http_requests_total` - Request counts by endpoint/status
- `callscore_api_http_request_duration_seconds` - Request latency
- `callscore_jobs_created_total` - Jobs created
- `callscore_jobs_completed_total` - Jobs completed (by status)
- `callscore_job_processing_seconds` - Processing duration
- `callscore_rate_limit_hits_total` - Rate limit rejections

### Prometheus/Grafana Setup

```yaml
# prometheus.yml
scrape_configs:
  - job_name: 'callscore-api'
    static_configs:
      - targets: ['callscore-api:8000']
    metrics_path: '/metrics'
```

### Log Aggregation

Logs are JSON-formatted for easy parsing. Configure your log aggregator:

```bash
# Example: Forward to Datadog
docker run -d \
  -e DD_API_KEY=<your-key> \
  -v /var/run/docker.sock:/var/run/docker.sock \
  datadog/agent:latest
```

Log fields:
- `timestamp`: ISO 8601 timestamp
- `level`: Log level (INFO, WARNING, ERROR)
- `logger`: Logger name
- `message`: Log message
- `correlation_id`: Request correlation ID
- `service`: Service name (callscore-api)

## Scaling

### API Scaling

The API is stateless and can be horizontally scaled:

```bash
# Docker Compose
docker-compose up -d --scale api=3

# Kubernetes
kubectl scale deployment callscore-api --replicas=5
```

### Worker Scaling

Workers require GPU resources. Scale based on GPU availability:

```bash
# Add more workers (each needs a GPU)
docker-compose up -d --scale worker=2
```

## Security Checklist

- [ ] Set `DEBUG=false` in production
- [ ] Configure `CORS_ORIGINS` with specific domains
- [ ] Use strong database passwords
- [ ] Enable TLS/HTTPS via reverse proxy
- [ ] Configure rate limiting appropriately
- [ ] Rotate API keys periodically
- [ ] Enable audit logging
- [ ] Set up log retention policies
- [ ] Configure firewall rules
- [ ] Use secrets management (Vault, AWS Secrets Manager)

## Backup & Recovery

### Database Backup

```bash
# PostgreSQL backup
pg_dump -h localhost -U callscore -d callscore > backup.sql

# Restore
psql -h localhost -U callscore -d callscore < backup.sql
```

### Redis Backup

Redis is used for rate limiting and task queue. Data loss is recoverable:
- Rate limits reset on restart
- Pending tasks may be lost (jobs remain in database as "queued")

## Troubleshooting

See [TROUBLESHOOTING.md](./TROUBLESHOOTING.md) for common issues and solutions.
