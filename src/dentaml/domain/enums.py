"""Domain enumerations for DentaML."""

from enum import Enum


class ClaimStatus(str, Enum):
    """Claim adjudication status."""

    APPROVED = "approved"
    DENIED = "denied"
    PENDING = "pending"
    SUBMITTED = "submitted"


class RiskLevel(str, Enum):
    """Provider risk classification."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TriageAction(str, Enum):
    """Automated triage decision."""

    AUTO_APPROVE = "auto_approve"
    MANUAL_REVIEW = "manual_review"
    ESCALATE = "escalate"
