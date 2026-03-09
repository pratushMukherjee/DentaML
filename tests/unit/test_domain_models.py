"""Tests for domain models and enums."""

from datetime import datetime

from dentaml.domain.enums import ClaimStatus, RiskLevel, TriageAction
from dentaml.domain.models import (
    AnomalyResult,
    ClaimPrediction,
    ProviderRiskScore,
    TriageDecision,
    TriageReport,
)


class TestEnums:
    def test_claim_status_values(self):
        assert ClaimStatus.APPROVED.value == "approved"
        assert ClaimStatus.DENIED.value == "denied"
        assert ClaimStatus.PENDING.value == "pending"

    def test_risk_level_ordering(self):
        levels = [RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.CRITICAL]
        assert len(levels) == 4

    def test_triage_action_values(self):
        assert TriageAction.AUTO_APPROVE.value == "auto_approve"
        assert TriageAction.MANUAL_REVIEW.value == "manual_review"
        assert TriageAction.ESCALATE.value == "escalate"


class TestClaimPrediction:
    def test_create(self):
        pred = ClaimPrediction(
            claim_id="CLM-000001",
            predicted_status=ClaimStatus.APPROVED,
            confidence=0.95,
            top_features=[("overbill_ratio", 0.15), ("payment_ratio", 0.12)],
        )
        assert pred.claim_id == "CLM-000001"
        assert pred.confidence == 0.95
        assert len(pred.top_features) == 2


class TestAnomalyResult:
    def test_create(self):
        result = AnomalyResult(
            claim_id="CLM-000002",
            is_anomaly=True,
            anomaly_score=-0.8,
            reasons=["Billed 3x above procedure mean"],
        )
        assert result.is_anomaly is True
        assert len(result.reasons) == 1


class TestProviderRiskScore:
    def test_create(self):
        score = ProviderRiskScore(
            provider_id="PROV-001",
            provider_name="Test Dental",
            risk_level=RiskLevel.HIGH,
            composite_score=0.75,
            denial_rate=0.25,
            anomaly_rate=0.10,
            cost_variance=1.5,
            total_claims=100,
        )
        assert score.risk_level == RiskLevel.HIGH
        assert score.composite_score == 0.75


class TestTriageReport:
    def test_auto_approve_rate(self):
        decision = TriageDecision(
            claim_id="CLM-000001",
            action=TriageAction.AUTO_APPROVE,
            prediction=ClaimPrediction(
                claim_id="CLM-000001",
                predicted_status=ClaimStatus.APPROVED,
                confidence=0.95,
            ),
            anomaly=AnomalyResult(
                claim_id="CLM-000001",
                is_anomaly=False,
                anomaly_score=-0.2,
            ),
            reason="High confidence, no anomaly",
        )
        report = TriageReport(
            run_id="test-001",
            total_claims=10,
            auto_approved=7,
            manual_review=2,
            escalated=1,
            decisions=[decision],
        )
        assert report.auto_approve_rate == 0.7
        assert isinstance(report.timestamp, datetime)
