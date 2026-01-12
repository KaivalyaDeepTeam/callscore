"""
Quality Scorecard for Sales Calls.

Scores sales calls on 21 parameters totaling 100 points.
Designed to match manual audit team scoring 100%.
"""

from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum


class Verdict(Enum):
    """Scoring verdict for a parameter."""
    NO_MARKDOWN = "No Markdown"
    MARKDOWN = "Markdown"
    MINOR_MARKDOWN = "Minor Markdown"
    MAJOR_MARKDOWN = "Major Markdown"
    NOT_APPLICABLE = "Not Applicable"


@dataclass
class ParameterScore:
    """Score for a single quality parameter."""
    id: int
    name: str
    max_score: int
    score: int
    verdict: str  # "No Markdown", "Markdown", "Minor Markdown", etc.
    evidence: str  # Quote or note explaining the score
    improvement: Optional[str] = None  # Suggestion if markdown

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "max_score": self.max_score,
            "score": self.score,
            "verdict": self.verdict,
            "evidence": self.evidence,
            "improvement": self.improvement
        }


@dataclass
class QualityScorecard:
    """Complete quality scorecard for a sales call."""
    total_score: int = 0
    parameters: List[ParameterScore] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    improvements: List[str] = field(default_factory=list)
    summary: str = ""

    @property
    def max_possible_score(self) -> int:
        return 100

    @property
    def percentage(self) -> float:
        return (self.total_score / self.max_possible_score) * 100

    @property
    def grade(self) -> str:
        """Get letter grade based on score."""
        if self.total_score >= 90:
            return "A"
        elif self.total_score >= 80:
            return "B"
        elif self.total_score >= 70:
            return "C"
        elif self.total_score >= 60:
            return "D"
        else:
            return "F"

    @property
    def markdown_count(self) -> int:
        """Count parameters with markdown."""
        return sum(1 for p in self.parameters if p.verdict in ["Markdown", "Major Markdown"])

    @property
    def minor_markdown_count(self) -> int:
        """Count parameters with minor markdown."""
        return sum(1 for p in self.parameters if p.verdict == "Minor Markdown")

    def get_parameter(self, param_id: int) -> Optional[ParameterScore]:
        """Get a specific parameter by ID."""
        for p in self.parameters:
            if p.id == param_id:
                return p
        return None

    def get_low_scoring_parameters(self, threshold: float = 0.5) -> List[ParameterScore]:
        """Get parameters scoring below threshold of max."""
        return [p for p in self.parameters if p.score < p.max_score * threshold]

    def to_dict(self) -> dict:
        return {
            "total_score": self.total_score,
            "max_score": self.max_possible_score,
            "percentage": round(self.percentage, 1),
            "grade": self.grade,
            "markdown_count": self.markdown_count,
            "minor_markdown_count": self.minor_markdown_count,
            "parameters": [p.to_dict() for p in self.parameters],
            "strengths": self.strengths,
            "improvements": self.improvements,
            "summary": self.summary
        }

    @classmethod
    def from_dict(cls, data: dict) -> "QualityScorecard":
        """Create QualityScorecard from dictionary (e.g., from OpenAI response)."""
        parameters = []
        for p in data.get("parameters", []):
            parameters.append(ParameterScore(
                id=p.get("id", 0),
                name=p.get("name", ""),
                max_score=p.get("max_score", 0),
                score=p.get("score", 0),
                verdict=p.get("verdict", "No Markdown"),
                evidence=p.get("evidence", ""),
                improvement=p.get("improvement")
            ))

        return cls(
            total_score=data.get("total_score", 0),
            parameters=parameters,
            strengths=data.get("strengths", []),
            improvements=data.get("improvements", []),
            summary=data.get("summary", "")
        )


# Quality Parameters Definition
QUALITY_PARAMETERS = [
    {
        "id": 1,
        "name": "Call Opening",
        "max_score": 2,
        "criteria": "SE introduces name, role, company + confirms learner name within 8 seconds",
        "markdown_criteria": "Missing introduction, branding, or learner name confirmation"
    },
    {
        "id": 2,
        "name": "Probing/Profiling",
        "max_score": 5,
        "criteria": "SE asks relevant probing questions to understand/create need",
        "markdown_criteria": "SE fails to ask probing questions when necessary"
    },
    {
        "id": 3,
        "name": "Need Generated",
        "max_score": 5,
        "criteria": "SE identifies pain points and creates awareness of solution",
        "markdown_criteria": "SE fails to create need when learner expectation doesn't match"
    },
    {
        "id": 4,
        "name": "Elite/Pro Plan Justification",
        "max_score": 10,
        "criteria": "SE explains WHY Elite/Pro plan is beneficial with topper testimonies",
        "markdown_criteria": "SE doesn't explain importance when required"
    },
    {
        "id": 5,
        "name": "Features & Benefits",
        "max_score": 8,
        "criteria": "SE pitches need-based features relevant to learner",
        "markdown_criteria": "Wrong/irrelevant features (Major=0) or misses key features (Minor=4)"
    },
    {
        "id": 6,
        "name": "Information Accuracy",
        "max_score": 2,
        "criteria": "All information is accurate and complete",
        "markdown_criteria": "Wrong or incomplete information given"
    },
    {
        "id": 7,
        "name": "Competitor Benchmarking",
        "max_score": 5,
        "criteria": "SE differentiates company from competitors when asked",
        "markdown_criteria": "SE fails to compare when required"
    },
    {
        "id": 8,
        "name": "Sales Driven Call",
        "max_score": 6,
        "criteria": "SE maintains sales direction with probing, persuasion, urgency",
        "markdown_criteria": "Call becomes purely informational, no sales drive"
    },
    {
        "id": 9,
        "name": "Educator Credibility",
        "max_score": 10,
        "criteria": "SE mentions at least one educator with name, subject, achievements",
        "markdown_criteria": "SE fails to mention educator when necessary"
    },
    {
        "id": 10,
        "name": "EMI",
        "max_score": 5,
        "criteria": "SE explains EMI options when learner mentions affordability concerns",
        "markdown_criteria": "EMI needed but not mentioned"
    },
    {
        "id": 11,
        "name": "Objection Handling",
        "max_score": 6,
        "criteria": "SE probes objection reason AND provides appropriate rebuttal",
        "markdown_criteria": "No probing (Minor=3) or no rebuttal (Minor=3) or neither (Major=0)"
    },
    {
        "id": 12,
        "name": "Address All Queries",
        "max_score": 2,
        "criteria": "SE answers all learner questions",
        "markdown_criteria": "SE answers only some questions, skips others"
    },
    {
        "id": 13,
        "name": "Urgency Creation",
        "max_score": 5,
        "criteria": "SE creates urgency using price, time, validity, rank logic",
        "markdown_criteria": "SE fails to create urgency"
    },
    {
        "id": 14,
        "name": "Communication Parameters",
        "max_score": 3,
        "criteria": "Clear speech, grammar, empathy, active listening, no slang/fillers",
        "markdown_criteria": "Uses slang, fillers, unclear speech, interrupts"
    },
    {
        "id": 15,
        "name": "Enthusiasm",
        "max_score": 5,
        "criteria": "SE sounds energetic, positive, confident",
        "markdown_criteria": "SE sounds dull, disinterested, robotic"
    },
    {
        "id": 16,
        "name": "Referral Pitch",
        "max_score": 2,
        "criteria": "SE asks for referrals when appropriate",
        "markdown_criteria": "SE misses referral opportunity"
    },
    {
        "id": 17,
        "name": "Documentation - Notes",
        "max_score": 2,
        "criteria": "Correct, complete notes added",
        "markdown_criteria": "Notes missing, incorrect, or too short"
    },
    {
        "id": 18,
        "name": "Documentation - Lead Stage",
        "max_score": 4,
        "criteria": "Correct disposition selected",
        "markdown_criteria": "Wrong disposition"
    },
    {
        "id": 19,
        "name": "Closing",
        "max_score": 5,
        "criteria": "Structured closing with summary, next steps, follow-up time",
        "markdown_criteria": "Abrupt ending without closure"
    },
    {
        "id": 20,
        "name": "Up-Selling",
        "max_score": 3,
        "criteria": "SE recommends higher plan when learner profile justifies it",
        "markdown_criteria": "SE misses clear upsell opportunity"
    },
    {
        "id": 21,
        "name": "Call Control",
        "max_score": 5,
        "criteria": "SE leads conversation, keeps learner engaged, doesn't give up",
        "markdown_criteria": "SE loses flow, lets learner exit without effort"
    }
]

# Total should be 100
assert sum(p["max_score"] for p in QUALITY_PARAMETERS) == 100, "Total max score should be 100"
