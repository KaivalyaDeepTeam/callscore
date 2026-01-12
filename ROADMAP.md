# Roadmap

This document outlines the vision and planned features for CallScore. This roadmap is subject to change based on community feedback and project priorities.

## Vision

CallScore aims to be the leading open-source solution for AI-powered call quality assessment, supporting businesses worldwide in improving their customer interactions through accurate transcription and intelligent quality auditing.

## Current Status (v1.0.0)

CallScore is production-ready with:

- Multi-model transcription (Whisper V3 + Hindi2Hinglish)
- Speaker diarization
- RAZT compliance auditing
- Quality scorecard with 21 parameters
- Support for 6 languages (Russian, Hindi, English, Arabic, Italian, Spanish)
- REST API with async processing
- Docker deployment support

## Planned Features

### Near-term

**Webhook Support**
- Real-time notifications when jobs complete
- Configurable webhook endpoints per API key
- Retry logic for failed deliveries

**Batch Processing**
- Submit multiple audio files in a single request
- Batch status tracking
- Bulk result retrieval

**Enhanced Analytics**
- Aggregate quality scores over time
- Trend analysis across calls
- Comparative agent performance metrics

**Additional Language Support**
- Portuguese
- French
- German
- Japanese
- Mandarin Chinese

### Medium-term

**Real-time Streaming**
- Live transcription during calls
- Real-time compliance alerts
- Streaming API via WebSockets

**Custom Audit Templates**
- User-defined quality parameters
- Custom compliance rules
- Industry-specific templates (healthcare, finance, etc.)

**Dashboard UI**
- Web-based interface for results
- Visual analytics and reporting
- Team management features

**Model Improvements**
- Enhanced accuracy for low-resource languages
- Better noise handling
- Improved speaker diarization for 3+ speakers

### Long-term

**On-premise Deployment**
- Kubernetes Helm charts
- Air-gapped installation support
- Enterprise SSO integration

**Advanced AI Features**
- Sentiment analysis
- Intent detection
- Conversation summarization
- Coaching recommendations

**Integration Ecosystem**
- CRM integrations (Salesforce, HubSpot)
- Call center platform connectors
- Zapier/Make automation support

## How to Contribute

We welcome community input on the roadmap:

1. **Request Features**: Open a [Feature Request](https://github.com/your-org/callscore/issues/new?template=feature_request.md)
2. **Vote on Issues**: React with :thumbsup: on issues you want prioritized
3. **Contribute Code**: See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines
4. **Discuss Ideas**: Start a conversation in [Discussions](https://github.com/your-org/callscore/discussions)

## Versioning

CallScore follows [Semantic Versioning](https://semver.org/):

- **Patch** (1.0.x): Bug fixes, security updates
- **Minor** (1.x.0): New features, backward compatible
- **Major** (x.0.0): Breaking changes

## Deprecation Policy

- Deprecated features are announced at least one minor version before removal
- Breaking changes are documented in release notes
- Migration guides are provided for major version upgrades

---

*Last updated: January 2025*
