"""Triage pipeline: ingest → classify → detect anomalies → score providers → apply rules → report."""

import logging
import uuid
from datetime import datetime

import pandas as pd

from dentaml.config.constants import AUTO_APPROVE_CONFIDENCE
from dentaml.data.feature_engineering import engineer_features, get_feature_matrix
from dentaml.data.loader import load_claims, load_providers
from dentaml.domain.enums import RiskLevel, TriageAction
from dentaml.domain.models import TriageDecision, TriageReport
from dentaml.models.anomaly_detector import AnomalyDetector
from dentaml.models.claim_classifier import ClaimClassifier
from dentaml.models.model_registry import load_model
from dentaml.models.provider_scorer import ProviderScorer

logger = logging.getLogger(__name__)


class TriagePipeline:
    """Automated claim triage: classify, detect anomalies, score providers, apply rules."""

    def __init__(
        self,
        classifier: ClaimClassifier | None = None,
        anomaly_detector: AnomalyDetector | None = None,
    ):
        self.classifier = classifier
        self.anomaly_detector = anomaly_detector

    def load_models(self) -> None:
        """Load trained models from disk."""
        self.classifier = load_model("claim_classifier")
        self.anomaly_detector = load_model("anomaly_detector")

    def run(self, claims_df: pd.DataFrame | None = None) -> TriageReport:
        """Execute the full triage pipeline."""
        if self.classifier is None or self.anomaly_detector is None:
            self.load_models()

        # 1. Load data
        if claims_df is None:
            claims_df = load_claims()
        providers = load_providers()
        logger.info(f"Triaging {len(claims_df)} claims...")

        # 2. Feature engineering
        df_feat = engineer_features(claims_df)
        X = get_feature_matrix(df_feat)

        # 3. Classify
        predictions = self.classifier.predict(df_feat)

        # 4. Detect anomalies
        anomalies = self.anomaly_detector.detect(df_feat)

        # 5. Score providers
        anomaly_flags = pd.Series(
            [a.is_anomaly for a in anomalies], index=claims_df.index
        )
        scorer = ProviderScorer(providers)
        provider_scores = scorer.score(claims_df, anomaly_flags)
        provider_risk_map = {s.provider_id: s.risk_level for s in provider_scores}

        # 6. Apply triage rules
        decisions = []
        auto_approved = 0
        manual_review = 0
        escalated = 0

        for pred, anom, (_, row) in zip(predictions, anomalies, claims_df.iterrows()):
            provider_risk = provider_risk_map.get(row["provider_id"], RiskLevel.LOW)

            action, reason = self._apply_rules(pred, anom, provider_risk)

            if action == TriageAction.AUTO_APPROVE:
                auto_approved += 1
            elif action == TriageAction.MANUAL_REVIEW:
                manual_review += 1
            else:
                escalated += 1

            decisions.append(
                TriageDecision(
                    claim_id=pred.claim_id,
                    action=action,
                    prediction=pred,
                    anomaly=anom,
                    reason=reason,
                )
            )

        report = TriageReport(
            run_id=str(uuid.uuid4())[:8],
            timestamp=datetime.now(),
            total_claims=len(claims_df),
            auto_approved=auto_approved,
            manual_review=manual_review,
            escalated=escalated,
            decisions=decisions,
        )

        logger.info(
            f"Triage complete: {auto_approved} auto-approved, "
            f"{manual_review} manual review, {escalated} escalated"
        )
        return report

    def _apply_rules(self, pred, anom, provider_risk: RiskLevel) -> tuple[TriageAction, str]:
        """Apply triage rules to determine action."""
        # Rule 1: Escalate if provider is high/critical risk
        if provider_risk in (RiskLevel.HIGH, RiskLevel.CRITICAL):
            return TriageAction.ESCALATE, f"Provider risk level: {provider_risk.value}"

        # Rule 2: Manual review if anomaly detected
        if anom.is_anomaly:
            return TriageAction.MANUAL_REVIEW, f"Anomaly detected: {'; '.join(anom.reasons)}"

        # Rule 3: Manual review if low confidence
        if pred.confidence < AUTO_APPROVE_CONFIDENCE:
            return TriageAction.MANUAL_REVIEW, f"Low confidence: {pred.confidence:.2f}"

        # Rule 4: Auto-approve if high confidence and no anomaly
        return TriageAction.AUTO_APPROVE, f"High confidence ({pred.confidence:.2f}), no anomaly"
