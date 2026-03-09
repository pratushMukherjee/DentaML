"""Tests for XGBoost claim classifier."""

import pandas as pd

from dentaml.data.feature_engineering import engineer_features, get_feature_matrix
from dentaml.domain.enums import ClaimStatus
from dentaml.models.claim_classifier import ClaimClassifier


class TestClaimClassifier:
    def _get_train_data(self, sample_claims_df):
        df = engineer_features(sample_claims_df)
        X = get_feature_matrix(df)
        y = df["target"]
        return df, X, y

    def test_fit_and_predict(self, sample_claims_df):
        df, X, y = self._get_train_data(sample_claims_df)
        clf = ClaimClassifier(scale_pos_weight=4.0)
        clf.fit(X, y)

        predictions = clf.predict(df)
        assert len(predictions) == len(df)
        for pred in predictions:
            assert pred.predicted_status in (ClaimStatus.APPROVED, ClaimStatus.DENIED)
            assert 0.0 <= pred.confidence <= 1.0

    def test_feature_importances(self, sample_claims_df):
        _, X, y = self._get_train_data(sample_claims_df)
        clf = ClaimClassifier()
        clf.fit(X, y)

        importances = clf.feature_importances
        assert len(importances) > 0
        assert all(isinstance(v, (float, int)) or hasattr(v, '__float__') for v in importances.values())

    def test_predict_proba_shape(self, sample_claims_df):
        _, X, y = self._get_train_data(sample_claims_df)
        clf = ClaimClassifier()
        clf.fit(X, y)

        proba = clf.predict_proba(X)
        assert proba.shape == (len(X), 2)
        assert (proba >= 0).all()
        assert (proba <= 1).all()

    def test_top_features_in_predictions(self, sample_claims_df):
        df, X, y = self._get_train_data(sample_claims_df)
        clf = ClaimClassifier()
        clf.fit(X, y)

        predictions = clf.predict(df)
        for pred in predictions:
            assert len(pred.top_features) == 5
            for name, score in pred.top_features:
                assert isinstance(name, str)
                assert isinstance(score, float)
