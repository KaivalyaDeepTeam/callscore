# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 1.0.x   | :white_check_mark: |
| < 1.0   | :x:                |

## Reporting a Vulnerability

We take the security of CallScore seriously. If you believe you have found a security vulnerability, please report it to us as described below.

### How to Report

**Please do NOT report security vulnerabilities through public GitHub issues.**

Instead, please report them via email to:

**Email**: kaivalyaanandpandey666@gmail.com

**Subject**: [SECURITY] CallScore Vulnerability Report

### What to Include

Please include the following information in your report:

- Type of vulnerability (e.g., SQL injection, XSS, authentication bypass)
- Full paths of source file(s) related to the vulnerability
- Step-by-step instructions to reproduce the issue
- Proof-of-concept or exploit code (if possible)
- Impact assessment of the vulnerability
- Any suggested remediation steps

### Severity Levels (CVSS-based)

We use the Common Vulnerability Scoring System (CVSS) to assess severity:

| Severity | CVSS Score | Response SLA | Resolution SLA | Example |
|----------|------------|--------------|----------------|---------|
| **Critical** | 9.0 - 10.0 | 4 hours | 7 days | Remote code execution, auth bypass |
| **High** | 7.0 - 8.9 | 24 hours | 14 days | SQL injection, privilege escalation |
| **Medium** | 4.0 - 6.9 | 48 hours | 30 days | XSS, information disclosure |
| **Low** | 0.1 - 3.9 | 7 days | 90 days | Minor info leaks, hardening issues |

### Response Timeline

- **Initial Response**: Within 48 hours (4 hours for Critical)
- **Status Update**: Within 7 days
- **Resolution Target**: Based on severity level (see table above)

### What to Expect

1. **Acknowledgment**: We will acknowledge receipt of your report within 48 hours.

2. **Investigation**: We will investigate the vulnerability and determine its impact.

3. **Updates**: We will keep you informed of our progress.

4. **Resolution**: Once resolved, we will notify you and discuss public disclosure timing.

5. **Credit**: We will credit you in the release notes (unless you prefer to remain anonymous).

### Disclosure Policy

- We follow a coordinated disclosure process
- We will work with you to understand and resolve the issue
- We will credit researchers who responsibly disclose vulnerabilities
- We request that you give us reasonable time to address the issue before public disclosure

## Security Best Practices for Users

### API Keys

- Never commit API keys to version control
- Use environment variables for sensitive configuration
- Rotate API keys regularly
- Use the API key rotation feature with grace periods

### Deployment

- Always use HTTPS in production
- Keep dependencies updated
- Enable rate limiting
- Use Redis for production rate limiting (not in-memory fallback)
- Monitor logs for suspicious activity

### Audio Files

- Validate file types before processing
- Set appropriate file size limits
- Clean up temporary files after processing
- Do not store sensitive audio longer than necessary

## Security Features

CallScore includes several security features:

- **Rate Limiting**: Configurable rate limits with Redis backend
- **API Key Authentication**: Secure API key hashing with SHA-256
- **API Key Rotation**: Rotate keys with grace periods
- **Circuit Breaker**: Protects against cascading failures
- **Input Validation**: File type and size validation
- **SQL Injection Prevention**: SQLAlchemy ORM with parameterized queries

## Contact

For any security concerns, contact:
- **Email**: kaivalyaanandpandey666@gmail.com
- **GitHub**: [@KaivalyaDeepTeam](https://github.com/KaivalyaDeepTeam)

---

Thank you for helping keep CallScore and its users safe!
