"""Integration tests for triage pipeline."""

import pandas as pd

from dentaml.data.feature_engineering import engineer_features, get_feature_matrix
from dentaml.domain.enums import TriageAction
from dentaml.models.anomaly_detector import AnomalyDetector
from dentaml.models.claim_classifier import ClaimClassifier
from dentaml.pipeline.triage_pipeline import TriagePipeline


class TestTriagePipeline:
    def _train_models(self, sample_claims_df):
        df = engineer_features(sample_claims_df)
        X = get_feature_matrix(df)
        y = df["target"]

        clf = ClaimClassifier(scale_pos_weight=4.0)
        clf.fit(X, y)

        detector = AnomalyDetector()
        detector.fit(X)

        return clf, detector

    def test_run_produces_report(self, sample_claims_df):
        clf, detector = self._train_models(sample_claims_df)

        pipeline = TriagePipeline(classifier=clf, anomaly_detector=detector)
        report = pipeline.run(claims_df=sample_claims_df)

        assert report.total_claims == len(sample_claims_df)
        assert report.auto_approved + report.manual_review + report.escalated == report.total_claims
        assert len(report.decisions) == report.total_claims

    def test_decisions_have_valid_actions(self, sample_claims_df):
        clf, detector = self._train_models(sample_claims_df)

        pipeline = TriagePipeline(classifier=clf, anomaly_detector=detector)
        report = pipeline.run(claims_df=sample_claims_df)

        for d in report.decisions:
            assert d.action in (
                TriageAction.AUTO_APPROVE,
                TriageAction.MANUAL_REVIEW,
                TriageAction.ESCALATE,
            )
            assert len(d.reason) > 0

    def test_auto_approve_rate(self, sample_claims_df):
        clf, detector = self._train_models(sample_claims_df)

        pipeline = TriagePipeline(classifier=clf, anomaly_detector=detector)
        report = pipeline.run(claims_df=sample_claims_df)

        assert 0.0 <= report.auto_approve_rate <= 1.0
