"""
RAZT (Red Alert / Zero Tolerance) Violation Detector.

Detects compliance violations in sales call transcripts:
- ZT (Zero Tolerance): Immediate termination violations
- RA (Red Alert): Warning + penalty violations
"""

from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum


class ViolationCategory(Enum):
    """RAZT violation categories."""
    ZT = "ZT"  # Zero Tolerance - Termination
    RA = "RA"  # Red Alert - Warning


class ViolationType(Enum):
    """Specific violation types."""
    # ZT Violations
    FINANCIAL_FRAUD = "Financial Fraud / Collecting Card Details / Proxy Payment"
    PROFANITY_MISBEHAVIOUR = "Profanity & Misbehaviour with Learner"
    ARGUMENTATIVE_ABRUPT = "Sarcasm, Argumentative Behaviour, Abrupt Call Handling"

    # RA Violations
    TALKING_ILL = "Talking Ill about Company, Employees or Policies"
    MISSELLING_FEATURES = "Mis-selling / Incorrect Features, Benefits, Pricing"
    DEAD_AIR = "Malpractice - Dead Air / Blank Calls / Voicemail"
    ATTRIBUTION_MALPRACTICE = "Malpractice in Attribution / Claiming Organic Sales"
    INCORRECT_ELIGIBILITY = "Incorrect Information on Eligibility, Plans or Discounts"
    INCORRECT_CODE = "Incorrect Code Punching / Communicating Wrong Code"
    ONE_DEVICE_VIOLATION = "One-Device Login Policy Violation"
    CALL_AVOIDANCE = "Call Avoidance / Not Talking After Call Connects"
    CLAIMING_ORGANIC = "Claiming Converted Sales"
    INCORRECT_DISPOSITION = "Incorrect Disposition"


@dataclass
class RAZTViolation:
    """A single RAZT violation."""
    category: str  # "ZT" or "RA"
    violation_type: str  # Specific violation name
    evidence: str  # Exact quote from transcript
    timestamp: Optional[str] = None  # Timestamp if available
    severity: str = "high"  # "critical" for ZT, "high" for RA
    explanation: str = ""  # Why this is a violation

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "violation_type": self.violation_type,
            "evidence": self.evidence,
            "timestamp": self.timestamp,
            "severity": self.severity,
            "explanation": self.explanation
        }


@dataclass
class RAZTResult:
    """Result of RAZT violation check."""
    has_zt_violation: bool = False
    has_ra_violation: bool = False
    violations: List[RAZTViolation] = field(default_factory=list)
    summary: str = ""

    @property
    def has_any_violation(self) -> bool:
        return self.has_zt_violation or self.has_ra_violation

    @property
    def zt_violations(self) -> List[RAZTViolation]:
        return [v for v in self.violations if v.category == "ZT"]

    @property
    def ra_violations(self) -> List[RAZTViolation]:
        return [v for v in self.violations if v.category == "RA"]

    @property
    def action_required(self) -> str:
        """Get recommended action based on violations."""
        if self.has_zt_violation:
            return "TERMINATION"
        elif self.has_ra_violation:
            return "WARNING + PENALTY"
        return "NO ACTION"

    def to_dict(self) -> dict:
        return {
            "has_zt_violation": self.has_zt_violation,
            "has_ra_violation": self.has_ra_violation,
            "violations": [v.to_dict() for v in self.violations],
            "zt_count": len(self.zt_violations),
            "ra_count": len(self.ra_violations),
            "action_required": self.action_required,
            "summary": self.summary
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RAZTResult":
        """Create RAZTResult from dictionary (e.g., from OpenAI response)."""
        violations = []
        for v in data.get("violations", []):
            violations.append(RAZTViolation(
                category=v.get("category", "RA"),
                violation_type=v.get("violation_type", "Unknown"),
                evidence=v.get("evidence", ""),
                timestamp=v.get("timestamp"),
                severity=v.get("severity", "high"),
                explanation=v.get("explanation", "")
            ))

        return cls(
            has_zt_violation=data.get("has_zt_violation", False),
            has_ra_violation=data.get("has_ra_violation", False),
            violations=violations,
            summary=data.get("summary", "")
        )


# Violation descriptions for reference
ZT_VIOLATIONS = {
    "FINANCIAL_FRAUD": {
        "name": "Financial Fraud / Collecting Card Details / Proxy Payment",
        "scenarios": [
            "Asking for card details, CVV, OTP, password, PIN",
            "Asking to transfer to personal accounts",
            "Asking to share screen with payment details",
            "Asking for login credentials",
            "Storing/asking for card photos",
            "Directing to unofficial payment links",
            "Offering to pay and settle later"
        ],
        "action": "Termination"
    },
    "PROFANITY_MISBEHAVIOUR": {
        "name": "Profanity & Misbehaviour with Learner",
        "scenarios": [
            "Using foul/abusive language",
            "Sarcastic disrespectful comments",
            "Mocking financial status or knowledge",
            "Retaliating to learner's abuse",
            "Making fun of accent/region/background",
            "Discrimination remarks",
            "Aggressive/threatening manner"
        ],
        "action": "Termination"
    },
    "ARGUMENTATIVE_ABRUPT": {
        "name": "Sarcasm, Argumentative Behaviour, Abrupt Call Handling",
        "scenarios": [
            "Raising voice or harsh tone",
            "Laughing at learner's queries",
            "Abruptly disconnecting while learner talking",
            "Cutting call without callback info",
            "Arguing about policies",
            "Long holds without updates",
            "Repeatedly interrupting",
            "Defensive about past complaints"
        ],
        "action": "Termination"
    }
}

RA_VIOLATIONS = {
    "TALKING_ILL": {
        "name": "Talking Ill about Company, Employees or Policies",
        "scenarios": [
            "Speaking negatively about the company",
            "Disrespecting colleagues/managers",
            "Criticizing company policies",
            "Blaming company for own mistakes",
            "Discouraging complaints",
            "Sharing internal gossip",
            "Disrespecting brand ambassadors"
        ],
        "action": "Warning → Penalty → Termination"
    },
    "MISSELLING": {
        "name": "Mis-selling / Incorrect Features, Benefits, Pricing",
        "scenarios": [
            "Wrong/exaggerated feature information",
            "Overpromising mentorship/support",
            "Claiming non-existent groups",
            "Wrong plan details",
            "False refund/guarantee assurances"
        ],
        "action": "Warning → Penalty → Termination"
    },
    "DEAD_AIR": {
        "name": "Malpractice - Dead Air / Blank Calls",
        "scenarios": [
            ">10 min dead air in a week",
            "Blank calls without voicemail 30+ sec",
            "Connected but not speaking",
            "Repeated connect/disconnect",
            "Using blank calls to clear queues"
        ],
        "action": "Warning → Penalty → Termination"
    },
    "ATTRIBUTION_MALPRACTICE": {
        "name": "Malpractice in Attribution / Claiming Organic Sales",
        "scenarios": [
            "Contacting organic purchasers to reconvert",
            "Manipulating attribution for credit",
            "Suggesting refund for better code",
            "Hiding that learner already paid"
        ],
        "action": "Warning → Penalty → Termination"
    },
    "INCORRECT_INFO": {
        "name": "Incorrect Information on Eligibility, Plans or Discounts",
        "scenarios": [
            "Incomplete eligibility info",
            "Not checking systems before confirming",
            "Wrong timelines for offers",
            "Pitching non-existent offers",
            "Rounded-off price only",
            "Not stating base + discounted price",
            "Wrong EMI info",
            "Assuring non-policy extensions"
        ],
        "action": "Warning → Penalty → Termination"
    }
}
