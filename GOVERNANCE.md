# Governance

This document describes the governance model for the CallScore project.

## Principles

CallScore is committed to being a transparent, community-driven open source project. Our governance model is designed to:

- Encourage broad participation
- Ensure technical excellence
- Maintain project sustainability
- Foster an inclusive environment

## Roles and Responsibilities

### Contributors

Anyone who contributes to the project through code, documentation, issue reports, or other means.

**Expectations:**
- Follow the [Code of Conduct](CODE_OF_CONDUCT.md)
- Follow the [Contributing Guidelines](CONTRIBUTING.md)
- Be respectful and constructive in discussions

### Maintainers

Maintainers are contributors who have demonstrated commitment to the project and have been granted additional responsibilities.

**Current Maintainers:**
- Kaivalya Anand Pandey ([@kaivalya](https://github.com/kaivalya)) - Project Lead

**Responsibilities:**
- Review and merge pull requests
- Triage and respond to issues
- Guide technical direction
- Mentor new contributors
- Ensure code quality and security

**How to Become a Maintainer:**
1. Demonstrate sustained contribution to the project
2. Show understanding of project architecture and goals
3. Exhibit good judgment in code reviews
4. Be nominated by an existing maintainer
5. Receive approval from the project lead

### Project Lead

The project lead has final authority on technical decisions and project direction.

**Responsibilities:**
- Set overall project vision and roadmap
- Make final decisions on disputed issues
- Manage releases
- Represent the project externally
- Ensure project sustainability

## Decision Making

### Consensus-Based Decisions

Most decisions are made through consensus among maintainers:

1. **Proposal**: Anyone can propose a change via issue or pull request
2. **Discussion**: Community discusses the proposal
3. **Review**: Maintainers review and provide feedback
4. **Approval**: Changes are approved when maintainers reach consensus
5. **Merge**: Approved changes are merged

### Escalation

When consensus cannot be reached:

1. Maintainers discuss the issue in a dedicated thread
2. If still unresolved after 7 days, the project lead makes the final decision
3. The decision and reasoning are documented publicly

### Major Decisions

Significant changes require broader input:

- Breaking API changes
- Major architecture changes
- Changes to governance
- Addition or removal of maintainers

These decisions require:
- A written proposal (RFC)
- Minimum 14-day comment period
- Approval from project lead and majority of maintainers

## Contributions

### Pull Request Process

1. All PRs require at least one maintainer approval
2. PRs should have passing CI checks
3. Breaking changes require additional review
4. Large changes should be discussed in an issue first

### Issue Management

- Issues are triaged within 7 days
- Bug reports are prioritized by severity
- Feature requests are evaluated against project roadmap
- Stale issues may be closed after 90 days of inactivity

## Releases

### Release Schedule

- Patch releases: As needed for bug fixes and security updates
- Minor releases: When new features are ready
- Major releases: For breaking changes (rare)

### Release Process

1. Maintainer proposes release with changelog
2. PR reviewed and approved
3. Release tagged and published to PyPI
4. Release notes published on GitHub

## Code of Conduct Enforcement

The project lead and maintainers are responsible for enforcing the [Code of Conduct](CODE_OF_CONDUCT.md). Reports are handled according to the process defined there.

## Changes to Governance

Changes to this governance document require:

1. A pull request with proposed changes
2. 14-day comment period
3. Approval from project lead
4. No unresolved objections from maintainers

## Contact

- **General Questions**: Open a GitHub Discussion
- **Security Issues**: See [SECURITY.md](SECURITY.md)
- **Governance Concerns**: Email the project lead

---

*This governance document was last updated on January 2025.*
