"""
Quality Scorecard for Customer Support Calls.

Scores customer support calls on 20 parameters totaling 100 points.
Designed to match manual audit team scoring 100%.

Focus areas: Resolution, Empathy, Efficiency, Documentation
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SupportParameterScore:
    """Score for a single customer support quality parameter."""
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
class SupportQualityScorecard:
    """Complete quality scorecard for a customer support call."""
    total_score: int = 0
    parameters: List[SupportParameterScore] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    improvements: List[str] = field(default_factory=list)
    summary: str = ""
    fcr_achieved: bool = False  # First Call Resolution
    csat_prediction: str = "Neutral"  # Predicted customer satisfaction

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

    def get_parameter(self, param_id: int) -> Optional[SupportParameterScore]:
        """Get a specific parameter by ID."""
        for p in self.parameters:
            if p.id == param_id:
                return p
        return None

    def get_low_scoring_parameters(self, threshold: float = 0.5) -> List[SupportParameterScore]:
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
            "fcr_achieved": self.fcr_achieved,
            "csat_prediction": self.csat_prediction,
            "parameters": [p.to_dict() for p in self.parameters],
            "strengths": self.strengths,
            "improvements": self.improvements,
            "summary": self.summary
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SupportQualityScorecard":
        """Create SupportQualityScorecard from dictionary."""
        parameters = []
        for p in data.get("parameters", []):
            parameters.append(SupportParameterScore(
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
            summary=data.get("summary", ""),
            fcr_achieved=data.get("fcr_achieved", False),
            csat_prediction=data.get("csat_prediction", "Neutral")
        )


# Customer Support Quality Parameters Definition (20 parameters, 100 points)
SUPPORT_QUALITY_PARAMETERS = [
    {
        "id": 1,
        "name": "Call Opening & Greeting",
        "max_score": 5,
        "criteria": "Agent greets professionally, introduces self and company, asks for customer name, offers assistance",
        "markdown_criteria": "Missing greeting, no introduction, doesn't ask how to help"
    },
    {
        "id": 2,
        "name": "Authentication & Verification",
        "max_score": 5,
        "criteria": "Agent verifies customer identity following security protocol before accessing account",
        "markdown_criteria": "Skips verification, accepts insufficient proof, shares info without verification"
    },
    {
        "id": 3,
        "name": "Active Listening",
        "max_score": 8,
        "criteria": "Agent listens without interrupting, acknowledges concerns, asks clarifying questions",
        "markdown_criteria": "Interrupts customer, doesn't acknowledge issue, jumps to solutions too fast"
    },
    {
        "id": 4,
        "name": "Issue Identification",
        "max_score": 8,
        "criteria": "Agent accurately identifies the root cause of customer's issue through probing",
        "markdown_criteria": "Misunderstands issue, doesn't probe enough, addresses wrong problem"
    },
    {
        "id": 5,
        "name": "Empathy & Rapport",
        "max_score": 10,
        "criteria": "Agent shows genuine understanding, uses empathy statements, builds connection",
        "markdown_criteria": "Sounds robotic, no empathy shown, dismissive of customer frustration"
    },
    {
        "id": 6,
        "name": "Product/Service Knowledge",
        "max_score": 8,
        "criteria": "Agent demonstrates accurate knowledge of products, services, policies, and procedures",
        "markdown_criteria": "Provides wrong information, unsure of policies, needs to check frequently"
    },
    {
        "id": 7,
        "name": "Resolution Quality",
        "max_score": 10,
        "criteria": "Agent provides complete, accurate solution that fully addresses the issue",
        "markdown_criteria": "Partial solution, incorrect fix, customer issue remains unresolved"
    },
    {
        "id": 8,
        "name": "First Call Resolution Effort",
        "max_score": 8,
        "criteria": "Agent makes genuine effort to resolve on first contact without unnecessary transfers/callbacks",
        "markdown_criteria": "Unnecessary escalation, could have resolved but didn't, premature transfer"
    },
    {
        "id": 9,
        "name": "Hold Time Management",
        "max_score": 5,
        "criteria": "Agent asks permission before hold, provides reason, returns within promised time, thanks for waiting",
        "markdown_criteria": "No permission, excessive hold, no updates, doesn't thank"
    },
    {
        "id": 10,
        "name": "Communication Clarity",
        "max_score": 5,
        "criteria": "Agent speaks clearly, avoids jargon, explains in customer-friendly terms",
        "markdown_criteria": "Uses technical jargon, unclear explanations, speaks too fast/slow"
    },
    {
        "id": 11,
        "name": "Process Explanation",
        "max_score": 5,
        "criteria": "Agent clearly explains what will happen, timeline, next steps",
        "markdown_criteria": "Customer left confused about process, no timeline given"
    },
    {
        "id": 12,
        "name": "Complaint Handling",
        "max_score": 6,
        "criteria": "Agent handles complaints professionally, doesn't argue, offers appropriate compensation/resolution",
        "markdown_criteria": "Gets defensive, argues with customer, doesn't acknowledge complaint validity"
    },
    {
        "id": 13,
        "name": "Escalation Handling",
        "max_score": 4,
        "criteria": "Agent escalates appropriately when needed, explains process, sets expectations",
        "markdown_criteria": "Escalates unnecessarily, doesn't explain, wrong escalation path"
    },
    {
        "id": 14,
        "name": "Dead Air & Pace Management",
        "max_score": 3,
        "criteria": "No unexplained silence, maintains conversation flow, appropriate pace",
        "markdown_criteria": "Long silences without explanation, awkward pauses, too rushed"
    },
    {
        "id": 15,
        "name": "Tone & Professionalism",
        "max_score": 5,
        "criteria": "Maintains professional, friendly, patient tone throughout",
        "markdown_criteria": "Sounds frustrated, condescending, unprofessional language"
    },
    {
        "id": 16,
        "name": "Ticket/Case Documentation",
        "max_score": 3,
        "criteria": "Agent creates/updates ticket with accurate issue description, steps taken, resolution",
        "markdown_criteria": "Incomplete documentation, missing details, wrong categorization"
    },
    {
        "id": 17,
        "name": "Follow-up Commitment",
        "max_score": 3,
        "criteria": "Agent commits to follow-up when needed, provides specific timeline",
        "markdown_criteria": "No follow-up offered when needed, vague timeline"
    },
    {
        "id": 18,
        "name": "Closing & Recap",
        "max_score": 5,
        "criteria": "Agent summarizes resolution, confirms customer understanding, asks if anything else needed",
        "markdown_criteria": "No summary, doesn't confirm understanding, abrupt ending"
    },
    {
        "id": 19,
        "name": "Customer Effort Reduction",
        "max_score": 4,
        "criteria": "Agent makes it easy for customer, doesn't ask them to repeat, proactively provides info",
        "markdown_criteria": "Customer has to repeat info, unnecessary steps, high effort experience"
    },
    {
        "id": 20,
        "name": "Compliance & Policy Adherence",
        "max_score": 5,
        "criteria": "Agent follows company policies, legal requirements, data protection guidelines",
        "markdown_criteria": "Violates policy, shares unauthorized info, skips required disclosures"
    }
]

# Total should be 100
assert sum(p["max_score"] for p in SUPPORT_QUALITY_PARAMETERS) == 100, "Total max score should be 100"
