# Contributing to CallScore

Thank you for your interest in contributing to CallScore! This document provides guidelines and information for contributors.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [How to Contribute](#how-to-contribute)
- [Development Setup](#development-setup)
- [Coding Standards](#coding-standards)
- [Pull Request Process](#pull-request-process)
- [Issue Guidelines](#issue-guidelines)
- [Community](#community)

## Code of Conduct

This project adheres to our [Code of Conduct](CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code. Please report unacceptable behavior to the maintainers.

## Getting Started

### Prerequisites

- Python 3.8 or higher
- Git
- Redis (optional, for rate limiting)
- FFmpeg (for audio processing)

### Quick Start

```bash
# Fork and clone the repository
git clone https://github.com/YOUR_USERNAME/callscore.git
cd callscore

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt  # Development dependencies

# Run tests to verify setup
pytest tests/
```

## How to Contribute

### Types of Contributions

We welcome many types of contributions:

- **Bug Reports**: Found a bug? Open an issue with details
- **Feature Requests**: Have an idea? We'd love to hear it
- **Code Contributions**: Bug fixes, new features, improvements
- **Documentation**: Improve docs, add examples, fix typos
- **Testing**: Add test cases, improve coverage
- **Translations**: Help translate to other languages

### First-Time Contributors

Look for issues labeled:
- `good first issue` - Great for newcomers
- `help wanted` - We need community help
- `documentation` - Documentation improvements

## Development Setup

### Project Structure

```
callscore/
├── api/                 # FastAPI REST API
│   ├── routes/          # API endpoints
│   ├── services/        # Business logic
│   ├── middleware/      # Request middleware
│   └── db/              # Database models
├── src/                 # Core transcription logic
│   ├── transcription/   # Whisper transcription
│   ├── diarization/     # Speaker diarization
│   └── audit/           # Call quality auditing
├── worker/              # Celery background tasks
├── tests/               # Test suite
│   ├── api/             # API tests
│   ├── unit/            # Unit tests
│   └── integration/     # Integration tests
├── scripts/             # Utility scripts
└── samples/             # Sample audio files
```

### Running the Development Server

```bash
# Start the API server
uvicorn api.main:app --reload --port 8000

# Start Celery worker (in another terminal)
celery -A worker.tasks worker --loglevel=info

# Start Redis (if using rate limiting)
redis-server
```

### Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=api --cov=src --cov-report=html

# Run specific test file
pytest tests/unit/test_circuit_breaker.py -v

# Run tests matching a pattern
pytest -k "test_rate_limit" -v
```

### Code Quality Tools

```bash
# Format code with black
black api/ src/ tests/

# Sort imports with isort
isort api/ src/ tests/

# Lint with flake8
flake8 api/ src/ tests/

# Type checking with mypy
mypy api/ src/
```

## Coding Standards

### Python Style Guide

- Follow [PEP 8](https://pep8.org/) style guidelines
- Use [Black](https://black.readthedocs.io/) for code formatting
- Maximum line length: 100 characters
- Use type hints for function signatures

### Code Example

```python
from typing import Optional

from api.exceptions import ValidationError


def process_audio(
    file_path: str,
    language: str = "en",
    device: Optional[str] = None,
) -> dict:
    """
    Process an audio file for transcription.

    Args:
        file_path: Path to the audio file.
        language: Language code (e.g., 'en', 'es', 'ru').
        device: Processing device ('cpu', 'cuda', 'mps').

    Returns:
        Dictionary containing transcription results.

    Raises:
        ValidationError: If the file format is not supported.
    """
    if not file_path.endswith(('.wav', '.mp3', '.m4a')):
        raise ValidationError(f"Unsupported file format: {file_path}")

    # Implementation here
    return {"status": "success"}
```

### Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <description>

[optional body]

[optional footer]
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, etc.)
- `refactor`: Code refactoring
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

**Examples:**
```
feat(api): add batch processing endpoint
fix(transcription): handle empty audio files gracefully
docs(readme): update installation instructions
test(auth): add API key rotation tests
```

### Branch Naming

```
feature/short-description
bugfix/issue-number-description
docs/what-changed
refactor/component-name
```

## Pull Request Process

### Before Submitting

1. **Create an issue first** for significant changes
2. **Fork the repository** and create your branch from `main`
3. **Write tests** for new functionality
4. **Update documentation** if needed
5. **Run the test suite** and ensure all tests pass
6. **Run linters** and fix any issues

### PR Checklist

- [ ] Tests pass locally (`pytest tests/`)
- [ ] Code follows project style guidelines
- [ ] Documentation updated (if applicable)
- [ ] Commit messages follow conventions
- [ ] PR description explains the changes
- [ ] Linked to relevant issue(s)

### Review Process

1. Submit your PR with a clear description
2. Maintainers will review within 1-2 weeks
3. Address any feedback or requested changes
4. Once approved, a maintainer will merge your PR

### After Merge

- Delete your feature branch
- Pull the latest `main` to your fork
- Celebrate your contribution! 🎉

## Issue Guidelines

### Bug Reports

Include:
- **Description**: Clear description of the bug
- **Steps to Reproduce**: Minimal steps to reproduce
- **Expected Behavior**: What should happen
- **Actual Behavior**: What actually happens
- **Environment**: OS, Python version, device (CPU/GPU)
- **Logs/Screenshots**: Any relevant output

### Feature Requests

Include:
- **Problem**: What problem does this solve?
- **Proposed Solution**: How would you like it to work?
- **Alternatives**: Other solutions you've considered
- **Use Case**: Who would benefit from this?

## Community

### Getting Help

- **GitHub Discussions**: Ask questions, share ideas
- **Issues**: Report bugs, request features
- **Discord**: Real-time chat (link in README)

### Recognition

Contributors are recognized in:
- Release notes
- CONTRIBUTORS.md file
- GitHub contributors page

### Maintainers

Current maintainers:
- **Kaivalya Anand Pandey** - [@KaivalyaDeepTeam](https://github.com/KaivalyaDeepTeam)

### Contact

- **Email**: kaivalyaanandpandey666@gmail.com
- **GitHub Issues**: [Report bugs or request features](https://github.com/KaivalyaDeepTeam/callscore/issues)

---

## License

By contributing to CallScore, you agree that your contributions will be licensed under the project's license.

---

Thank you for contributing to CallScore! Your efforts help make call analysis accessible to everyone.
