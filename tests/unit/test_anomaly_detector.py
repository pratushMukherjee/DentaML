"""Tests for Isolation Forest anomaly detector."""

from dentaml.data.feature_engineering import engineer_features, get_feature_matrix
from dentaml.models.anomaly_detector import AnomalyDetector


class TestAnomalyDetector:
    def _get_features(self, sample_claims_df):
        df = engineer_features(sample_claims_df)
        X = get_feature_matrix(df)
        return df, X

    def test_fit_and_detect(self, sample_claims_df):
        df, X = self._get_features(sample_claims_df)
        detector = AnomalyDetector()
        detector.fit(X)

        results = detector.detect(df)
        assert len(results) == len(df)
        for r in results:
            assert isinstance(r.is_anomaly, bool)
            assert isinstance(r.anomaly_score, float)

    def test_anomalies_have_reasons(self, sample_claims_df):
        df, X = self._get_features(sample_claims_df)
        detector = AnomalyDetector()
        detector.fit(X)

        results = detector.detect(df)
        for r in results:
            if r.is_anomaly:
                assert len(r.reasons) > 0

    def test_anomaly_rate(self, sample_claims_df):
        _, X = self._get_features(sample_claims_df)
        detector = AnomalyDetector()
        detector.fit(X)

        rate = detector.anomaly_rate(X)
        assert 0.0 <= rate <= 1.0
