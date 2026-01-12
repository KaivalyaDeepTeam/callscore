"""
Sales Audit Module for CallScore.

Provides RAZT (Red Alert / Zero Tolerance) detection and Quality Scorecard scoring
for sales call transcripts using OpenAI models.
"""

from .sales_auditor import SalesAuditor, AuditResult
from .razt_detector import RAZTResult, RAZTViolation
from .quality_scorer import QualityScorecard, ParameterScore

__all__ = [
    "SalesAuditor",
    "AuditResult",
    "RAZTResult",
    "RAZTViolation",
    "QualityScorecard",
    "ParameterScore",
]
