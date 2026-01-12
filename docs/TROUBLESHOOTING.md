# CallScore API Troubleshooting Guide

## Quick Diagnostics

### Health Check

```bash
curl -s http://localhost:8000/health | jq
```

Check the status of each component:
- `database`: PostgreSQL connection
- `redis`: Redis connection (rate limiting)
- `celery`: Celery broker connection
- `openai`: OpenAI API key configured

### View Logs

```bash
# API logs
docker logs callscore-api -f --tail 100

# Worker logs
docker logs callscore-worker -f --tail 100

# Filter by log level
docker logs callscore-api 2>&1 | jq 'select(.level == "ERROR")'
```

## Common Issues

### API Issues

#### 401 Unauthorized - "Missing API key"

**Cause**: Request doesn't include `X-API-Key` header.

**Solution**:
```bash
curl -H "X-API-Key: sk-sales-..." http://localhost:8000/status/job-id
```

#### 401 Unauthorized - "Invalid or expired API key"

**Cause**: API key doesn't exist, is deactivated, or has expired.

**Solution**:
1. Verify the API key exists in the database
2. Check if the key is active: `SELECT is_active, expires_at FROM api_keys WHERE key_prefix = 'sk-sales-...';`
3. Create a new API key if needed

#### 429 Too Many Requests

**Cause**: Rate limit exceeded.

**Solution**:
1. Wait for the `Retry-After` seconds indicated in the response
2. Reduce request frequency
3. Contact admin to increase rate limits for your API key

#### 500 Internal Server Error

**Cause**: Unhandled exception in the API.

**Solution**:
1. Check API logs for the error details
2. Look for the `correlation_id` in the response to find related logs
3. Common causes:
   - Database connection issues
   - Redis connection issues
   - Malformed data in request

### Database Issues

#### "Connection refused" or "Connection timed out"

**Cause**: PostgreSQL is not running or not accessible.

**Solution**:
```bash
# Check PostgreSQL status
docker logs callscore-postgres

# Test connection
psql -h localhost -U callscore -d callscore -c "SELECT 1"

# Check DATABASE_URL format
# Should be: postgresql+asyncpg://user:pass@host:5432/dbname
```

#### "Relation does not exist"

**Cause**: Database migrations haven't been run.

**Solution**:
```bash
# Run migrations
alembic upgrade head

# Verify tables exist
psql -c "\dt" callscore
```

### Redis Issues

#### Rate limiting not working

**Cause**: Redis connection failed, falling back to in-memory.

**Solution**:
1. Check Redis is running: `redis-cli ping`
2. Verify REDIS_URL environment variable
3. Check logs for "Redis unavailable for rate limiting" warning

#### Jobs stuck in "queued" status

**Cause**: Celery worker not processing tasks.

**Solution**:
```bash
# Check worker status
celery -A worker.celery_app inspect active

# Check broker connection
celery -A worker.celery_app inspect ping

# Restart worker
docker restart callscore-worker
```

### Worker/Processing Issues

#### Jobs failing with "Could not acquire GPU resources"

**Cause**: GPU is occupied or not available.

**Solution**:
1. Check GPU status: `nvidia-smi`
2. Only one job can process at a time per worker
3. Wait for current job to complete or restart worker

#### Jobs timing out

**Cause**: Processing taking longer than the 15-minute soft limit.

**Solution**:
1. Check audio file size (files >100MB may take longer)
2. Check GPU utilization during processing
3. Consider breaking large files into chunks

#### "CUDA out of memory"

**Cause**: GPU memory exhausted.

**Solution**:
1. Ensure only one worker per GPU
2. Restart worker to clear memory
3. Reduce batch size in transcription settings

### Configuration Issues

#### "Configuration validation failed"

**Cause**: Required environment variables missing or invalid.

**Solution**:
1. Check the error message for specific missing variables
2. Required variables:
   - `DATABASE_URL`
   - `OPENAI_API_KEY`
   - `REDIS_URL` (in production)
3. Verify format of connection strings

#### CORS errors in browser

**Cause**: Frontend domain not in CORS_ORIGINS.

**Solution**:
1. Add your frontend domain to CORS_ORIGINS
2. Format: `CORS_ORIGINS=https://app.example.com,https://api.example.com`
3. Restart API after changing

### Performance Issues

#### Slow API responses

**Diagnosis**:
```bash
# Check response times in metrics
curl -s http://localhost:8000/metrics | grep http_request_duration
```

**Solutions**:
1. Check database connection pool utilization
2. Add database indexes if needed
3. Scale API horizontally
4. Check Redis latency

#### High memory usage

**Diagnosis**:
```bash
docker stats callscore-api callscore-worker
```

**Solutions**:
1. Workers: Memory grows during processing, should release after job
2. API: Check for memory leaks in logs
3. Restart containers if memory doesn't decrease

## Log Analysis

### Finding Errors by Correlation ID

When an error occurs, the response includes a `correlation_id`:

```json
{"detail": "Internal server error", "correlation_id": "abc123"}
```

Find related logs:
```bash
docker logs callscore-api 2>&1 | jq 'select(.correlation_id == "abc123")'
```

### Common Log Patterns

#### Successful Request
```json
{"level": "INFO", "message": "Request completed", "status_code": 200, "duration_ms": 45.2}
```

#### Rate Limit Hit
```json
{"level": "WARNING", "message": "Rate limit exceeded", "client_id": "sk-sales-...", "path": "/process"}
```

#### Job Processing
```json
{"level": "INFO", "message": "Job queued for processing", "job_id": "...", "celery_task_id": "..."}
```

#### Authentication Failure
```json
{"level": "WARNING", "event": "api_key_expired", "key_prefix": "sk-sales-..."}
```

## Getting Help

If you can't resolve an issue:

1. Collect diagnostic information:
   - Health check output
   - Relevant log entries (with correlation IDs)
   - Environment configuration (without secrets)
   - Steps to reproduce

2. Check existing issues: https://github.com/your-org/callscore/issues

3. Open a new issue with the collected information

## Useful Commands

```bash
# Check all service status
docker-compose ps

# View real-time logs
docker-compose logs -f

# Restart all services
docker-compose restart

# Check database connection
docker exec -it callscore-api python -c "from api.db.database import engine; print('OK')"

# Check Celery tasks
docker exec -it callscore-worker celery -A worker.celery_app inspect active

# Clear rate limits (Redis)
docker exec -it callscore-redis redis-cli KEYS "ratelimit:*" | xargs redis-cli DEL

# Check GPU status
docker exec -it callscore-worker nvidia-smi
```
