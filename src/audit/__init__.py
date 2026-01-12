"""
Call Audit Module for CallScore.

Provides RAZT (Red Alert / Zero Tolerance) detection and Quality Scorecard scoring
for both Sales and Customer Support call transcripts using OpenAI models.

Two audit types available:
1. Sales Call Audit - 21 parameters focused on conversion and sales skills
2. Customer Support Audit - 20 parameters focused on resolution and service quality
"""

# Sales Audit
from .sales_auditor import SalesAuditor, AuditResult
from .razt_detector import RAZTResult, RAZTViolation
from .quality_scorer import QualityScorecard, ParameterScore

# Customer Support Audit
from .support_auditor import CustomerSupportAuditor, SupportAuditResult
from .support_quality_scorer import SupportQualityScorecard, SupportParameterScore

__all__ = [
    # Sales Audit
    "SalesAuditor",
    "AuditResult",
    "RAZTResult",
    "RAZTViolation",
    "QualityScorecard",
    "ParameterScore",
    # Customer Support Audit
    "CustomerSupportAuditor",
    "SupportAuditResult",
    "SupportQualityScorecard",
    "SupportParameterScore",
]
