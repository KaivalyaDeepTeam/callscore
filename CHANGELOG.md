# Changelog

All notable changes to CallScore will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- GitHub Actions CI/CD pipeline
- Issue and PR templates
- Security policy documentation

## [1.0.0] - 2025-01-12

### Added

#### Core Features
- **Transcription Engine**: Whisper Large V3 integration for accurate speech-to-text
- **Speaker Diarization**: Multi-speaker identification and separation
- **Dual Transcription**: Combined transcription with speaker labels

#### Audit Modules
- **Sales Call Audit**: 21-parameter quality scoring (100 points)
  - RAZT (Red Alert/Zero Tolerance) violation detection
  - Quality scorecard generation
  - OpenAI GPT-4o integration for analysis
  
- **Customer Support Audit**: 20-parameter quality scoring (100 points)
  - First Call Resolution (FCR) tracking
  - CSAT prediction
  - Support-specific RAZT violations

#### Multilingual Support
- English (en)
- Spanish (es)
- Italian (it)
- Russian (ru)
- Arabic (ar)
- Hindi (hi)

#### Production Features
- Circuit breaker pattern for OpenAI API
- Redis service with dependency injection
- In-memory fallback for rate limiting
- Connection pool monitoring
- API key rotation with grace periods
- Comprehensive exception hierarchy

#### API
- FastAPI REST API
- Job queue system with Celery
- Rate limiting middleware
- API key authentication
- Health check endpoints

#### Developer Experience
- 121 unit and integration tests
- Sample audio files with transcripts
- Download script for test samples
- Apple Silicon M3/MPS optimization
- CONTRIBUTING.md guidelines
- CODE_OF_CONDUCT.md

### Security
- API key hashing with SHA-256
- Input validation for file uploads
- SQL injection prevention via ORM
- Rate limiting per API key

## [0.1.0] - 2025-01-01

### Added
- Initial project structure
- Basic transcription functionality
- SQLite database support
- Docker configuration

---

## Release Notes

### Version 1.0.0

This is the first production-ready release of CallScore, featuring:

- **Full audit capabilities** for both sales and customer support calls
- **Enterprise-grade reliability** with circuit breakers and graceful degradation
- **Multilingual support** for 6 languages
- **Comprehensive testing** with 121 passing tests
- **Open source ready** with governance documents and CI/CD

#### Upgrade Instructions

For new installations:
```bash
git clone https://github.com/KaivalyaDeepTeam/callscore.git
cd callscore
pip install -r requirements.txt
python scripts/download_samples.py
```

#### Known Issues

- Archive.org sample downloads may fail intermittently (503 errors)
- Use `--generate-synthetic` flag for alternative test audio

[Unreleased]: https://github.com/KaivalyaDeepTeam/callscore/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/KaivalyaDeepTeam/callscore/releases/tag/v1.0.0
[0.1.0]: https://github.com/KaivalyaDeepTeam/callscore/releases/tag/v0.1.0
