"""Feature engineering: transform raw claims into ML-ready features."""

import numpy as np
import pandas as pd

from dentaml.config.constants import (
    ALL_FEATURES,
    CDT_CATEGORIES,
    EXPECTED_COVERAGE_PCT,
    MAJOR_PROCEDURES,
    PLAN_IS_PPO,
    PLAN_TIER,
    PROCEDURE_CATEGORIES,
)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build all features from raw claims DataFrame.

    Returns a new DataFrame with only the engineered feature columns
    (plus claim_id and target label if present).
    """
    out = df.copy()

    # --- Cost ratios ---
    out["overbill_ratio"] = (out["billed_amount"] - out["allowed_amount"]) / out[
        "allowed_amount"
    ].clip(lower=1.0)
    out["payment_ratio"] = out["paid_amount"] / out["billed_amount"].clip(lower=1.0)
    out["patient_burden"] = out["patient_responsibility"] / out["billed_amount"].clip(lower=1.0)
    out["billed_amount_log"] = np.log1p(out["billed_amount"])

    # Cost z-score per procedure code
    proc_mean = out.groupby("procedure_code")["billed_amount"].transform("mean")
    proc_std = out.groupby("procedure_code")["billed_amount"].transform("std").clip(lower=1.0)
    out["cost_vs_procedure_mean"] = (out["billed_amount"] - proc_mean) / proc_std

    # --- Procedure features ---
    out["procedure_category"] = out["procedure_code"].map(CDT_CATEGORIES).fillna("other")
    for cat in PROCEDURE_CATEGORIES:
        out[f"cat_{cat}"] = (out["procedure_category"] == cat).astype(int)
    out["is_major_procedure"] = out["procedure_code"].isin(MAJOR_PROCEDURES).astype(int)

    proc_freq = out["procedure_code"].value_counts(normalize=True)
    out["procedure_frequency"] = out["procedure_code"].map(proc_freq)

    # --- Plan features ---
    out["is_ppo"] = out["plan_id"].map(PLAN_IS_PPO).fillna(False).astype(int)
    out["plan_tier"] = out["plan_id"].map(PLAN_TIER).fillna(0).astype(int)
    out["expected_coverage_pct"] = out["plan_id"].map(EXPECTED_COVERAGE_PCT).fillna(0.5)

    # --- Temporal features ---
    out["month"] = out["date_of_service"].dt.month
    out["quarter"] = out["date_of_service"].dt.quarter
    out["is_year_end"] = (out["month"] >= 11).astype(int)

    # --- Provider aggregates ---
    prov_agg = out.groupby("provider_id").agg(
        provider_claim_count=("claim_id", "count"),
        provider_denial_rate=(
            "claim_status",
            lambda x: (x == "denied").mean(),
        ),
        provider_avg_billed=("billed_amount", "mean"),
    )
    out = out.merge(prov_agg, on="provider_id", how="left")

    # Provider anomaly rate — placeholder (will be updated after anomaly detection)
    out["provider_anomaly_rate"] = 0.0

    # --- Patient aggregates ---
    pat_agg = out.groupby("patient_id").agg(
        patient_claim_count=("claim_id", "count"),
        patient_denial_rate=(
            "claim_status",
            lambda x: (x == "denied").mean(),
        ),
        patient_procedure_diversity=("procedure_code", "nunique"),
    )
    out = out.merge(pat_agg, on="patient_id", how="left")

    # --- Interaction features ---
    out["high_cost_low_coverage"] = (
        (out["billed_amount"] > out["billed_amount"].quantile(0.75))
        & (out["expected_coverage_pct"] < 0.6)
    ).astype(int)

    # --- Binary target ---
    if "claim_status" in out.columns:
        out["target"] = (out["claim_status"] == "denied").astype(int)

    return out


def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Extract just the feature columns used for modeling."""
    available = [c for c in ALL_FEATURES if c in df.columns]
    return df[available]
