"""Tests for provider risk scorer."""

import pandas as pd

from dentaml.domain.enums import RiskLevel
from dentaml.models.provider_scorer import ProviderScorer


class TestProviderScorer:
    def test_score_returns_all_providers(self, sample_claims_df):
        scorer = ProviderScorer()
        scores = scorer.score(sample_claims_df)
        provider_ids = sample_claims_df["provider_id"].nunique()
        assert len(scores) == provider_ids

    def test_scores_sorted_descending(self, sample_claims_df):
        scorer = ProviderScorer()
        scores = scorer.score(sample_claims_df)
        for i in range(len(scores) - 1):
            assert scores[i].composite_score >= scores[i + 1].composite_score

    def test_risk_level_classification(self, sample_claims_df):
        scorer = ProviderScorer()
        scores = scorer.score(sample_claims_df)
        for s in scores:
            assert s.risk_level in (RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.CRITICAL)
            assert 0.0 <= s.composite_score <= 1.0

    def test_uses_provider_names(self, sample_claims_df):
        providers = {
            "PROV-001": {"name": "Test Dental A"},
            "PROV-002": {"name": "Test Dental B"},
        }
        scorer = ProviderScorer(providers)
        scores = scorer.score(sample_claims_df)
        names = {s.provider_name for s in scores}
        assert "Test Dental A" in names or "Test Dental B" in names

    def test_with_anomaly_flags(self, sample_claims_df):
        scorer = ProviderScorer()
        anomaly_flags = pd.Series([False] * 8 + [True, True], index=sample_claims_df.index)
        scores = scorer.score(sample_claims_df, anomaly_flags=anomaly_flags)
        assert len(scores) > 0
