"""Domain models for DentaML predictions and reports."""

from datetime import datetime

from pydantic import BaseModel, Field

from dentaml.domain.enums import ClaimStatus, RiskLevel, TriageAction


class ClaimPrediction(BaseModel):
    """Result of claim approval/denial classification."""

    claim_id: str
    predicted_status: ClaimStatus
    confidence: float = Field(ge=0.0, le=1.0)
    top_features: list[tuple[str, float]] = Field(default_factory=list)


class AnomalyResult(BaseModel):
    """Result of anomaly detection for a single claim."""

    claim_id: str
    is_anomaly: bool
    anomaly_score: float
    reasons: list[str] = Field(default_factory=list)


class ProviderRiskScore(BaseModel):
    """Composite risk score for a provider."""

    provider_id: str
    provider_name: str
    risk_level: RiskLevel
    composite_score: float = Field(ge=0.0, le=1.0)
    denial_rate: float
    anomaly_rate: float
    cost_variance: float
    total_claims: int


class TriageDecision(BaseModel):
    """Triage decision for a single claim."""

    claim_id: str
    action: TriageAction
    prediction: ClaimPrediction
    anomaly: AnomalyResult
    reason: str


class TriageReport(BaseModel):
    """Summary report for a batch triage run."""

    run_id: str
    timestamp: datetime = Field(default_factory=datetime.now)
    total_claims: int
    auto_approved: int
    manual_review: int
    escalated: int
    decisions: list[TriageDecision]

    @property
    def auto_approve_rate(self) -> float:
        return self.auto_approved / self.total_claims if self.total_claims else 0.0
