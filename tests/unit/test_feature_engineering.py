"""Tests for feature engineering pipeline."""

import numpy as np
import pandas as pd

from dentaml.config.constants import ALL_FEATURES, PROCEDURE_CATEGORIES
from dentaml.data.feature_engineering import engineer_features, get_feature_matrix


class TestEngineerFeatures:
    def test_produces_all_expected_features(self, sample_claims_df):
        result = engineer_features(sample_claims_df)
        for feat in ALL_FEATURES:
            assert feat in result.columns, f"Missing feature: {feat}"

    def test_overbill_ratio_positive_when_billed_exceeds_allowed(self, sample_claims_df):
        result = engineer_features(sample_claims_df)
        # Every row has billed >= allowed in our fixture
        assert (result["overbill_ratio"] >= 0).all()

    def test_payment_ratio_between_0_and_1(self, sample_claims_df):
        result = engineer_features(sample_claims_df)
        assert (result["payment_ratio"] >= 0).all()
        assert (result["payment_ratio"] <= 1.01).all()  # small float tolerance

    def test_patient_burden_between_0_and_1(self, sample_claims_df):
        result = engineer_features(sample_claims_df)
        assert (result["patient_burden"] >= 0).all()
        assert (result["patient_burden"] <= 1.01).all()

    def test_category_one_hot_encoding(self, sample_claims_df):
        result = engineer_features(sample_claims_df)
        for cat in PROCEDURE_CATEGORIES:
            col = f"cat_{cat}"
            assert col in result.columns
            assert set(result[col].unique()).issubset({0, 1})

    def test_is_major_procedure_flag(self, sample_claims_df):
        result = engineer_features(sample_claims_df)
        # D2740 (crown) is major
        crown_row = result[result["procedure_code"] == "D2740"]
        assert crown_row["is_major_procedure"].iloc[0] == 1
        # D0120 (exam) is not major
        exam_row = result[result["procedure_code"] == "D0120"]
        assert exam_row["is_major_procedure"].iloc[0] == 0

    def test_plan_features(self, sample_claims_df):
        result = engineer_features(sample_claims_df)
        gold_rows = result[result["plan_id"] == "DD-PPO-GOLD-2024"]
        assert gold_rows["is_ppo"].iloc[0] == 1
        assert gold_rows["plan_tier"].iloc[0] == 2
        assert gold_rows["expected_coverage_pct"].iloc[0] == 0.85

        hmo_rows = result[result["plan_id"] == "DD-HMO-BASIC-2024"]
        assert hmo_rows["is_ppo"].iloc[0] == 0
        assert hmo_rows["plan_tier"].iloc[0] == 0

    def test_temporal_features(self, sample_claims_df):
        result = engineer_features(sample_claims_df)
        assert result["month"].min() >= 1
        assert result["month"].max() <= 12
        assert result["quarter"].min() >= 1
        assert result["quarter"].max() <= 4
        # November and December should be year-end
        nov_dec = result[result["month"] >= 11]
        assert (nov_dec["is_year_end"] == 1).all()

    def test_provider_aggregates(self, sample_claims_df):
        result = engineer_features(sample_claims_df)
        assert "provider_claim_count" in result.columns
        assert "provider_denial_rate" in result.columns
        assert "provider_avg_billed" in result.columns

    def test_patient_aggregates(self, sample_claims_df):
        result = engineer_features(sample_claims_df)
        assert "patient_claim_count" in result.columns
        assert "patient_denial_rate" in result.columns
        assert "patient_procedure_diversity" in result.columns

    def test_target_column_created(self, sample_claims_df):
        result = engineer_features(sample_claims_df)
        assert "target" in result.columns
        # 2 denied out of 10
        assert result["target"].sum() == 2

    def test_billed_amount_log(self, sample_claims_df):
        result = engineer_features(sample_claims_df)
        assert (result["billed_amount_log"] > 0).all()
        expected = np.log1p(sample_claims_df["billed_amount"])
        np.testing.assert_array_almost_equal(result["billed_amount_log"], expected)


class TestGetFeatureMatrix:
    def test_returns_only_feature_columns(self, sample_claims_df):
        features_df = engineer_features(sample_claims_df)
        matrix = get_feature_matrix(features_df)
        for col in matrix.columns:
            assert col in ALL_FEATURES
        # Should not contain raw columns
        assert "claim_id" not in matrix.columns
        assert "patient_id" not in matrix.columns
