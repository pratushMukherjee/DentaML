"""Feature names, hyperparameters, and CDT category mappings."""

# --- CDT procedure code → category mapping ---
CDT_CATEGORIES: dict[str, str] = {
    # Diagnostic
    "D0120": "diagnostic",
    "D0150": "diagnostic",
    "D0210": "diagnostic",
    "D0274": "diagnostic",
    # Preventive
    "D1110": "preventive",
    "D1120": "preventive",
    # Restorative
    "D2140": "restorative",
    "D2391": "restorative",
    "D2392": "restorative",
    "D2740": "restorative",
    "D2750": "restorative",
    # Endodontics
    "D3310": "endodontics",
    "D3320": "endodontics",
    "D3330": "endodontics",
    # Periodontics
    "D4341": "periodontics",
    # Prosthodontics
    "D5110": "prosthodontics",
    # Oral Surgery
    "D7140": "oral_surgery",
    "D7210": "oral_surgery",
    # Orthodontics
    "D8080": "orthodontics",
}

PROCEDURE_CATEGORIES = [
    "diagnostic",
    "preventive",
    "restorative",
    "endodontics",
    "periodontics",
    "prosthodontics",
    "oral_surgery",
    "orthodontics",
]

# --- Plan mappings ---
PLAN_IS_PPO: dict[str, bool] = {
    "DD-PPO-GOLD-2024": True,
    "DD-PPO-SILVER-2024": True,
    "DD-HMO-BASIC-2024": False,
}

PLAN_TIER: dict[str, int] = {
    "DD-PPO-GOLD-2024": 2,
    "DD-PPO-SILVER-2024": 1,
    "DD-HMO-BASIC-2024": 0,
}

EXPECTED_COVERAGE_PCT: dict[str, float] = {
    "DD-PPO-GOLD-2024": 0.85,
    "DD-PPO-SILVER-2024": 0.70,
    "DD-HMO-BASIC-2024": 0.50,
}

# --- Major procedures (higher cost, more scrutiny) ---
MAJOR_PROCEDURES = {"D2740", "D2750", "D3310", "D3320", "D3330", "D5110", "D7210", "D8080"}

# --- Feature column lists ---
COST_FEATURES = [
    "overbill_ratio",
    "payment_ratio",
    "patient_burden",
    "cost_vs_procedure_mean",
    "billed_amount_log",
]

PROCEDURE_FEATURES = [
    "is_major_procedure",
    "procedure_frequency",
] + [f"cat_{c}" for c in PROCEDURE_CATEGORIES]

PLAN_FEATURES = [
    "is_ppo",
    "plan_tier",
    "expected_coverage_pct",
]

TEMPORAL_FEATURES = [
    "month",
    "quarter",
    "is_year_end",
]

PROVIDER_AGG_FEATURES = [
    "provider_claim_count",
    "provider_denial_rate",
    "provider_avg_billed",
    "provider_anomaly_rate",
]

PATIENT_AGG_FEATURES = [
    "patient_claim_count",
    "patient_denial_rate",
    "patient_procedure_diversity",
]

INTERACTION_FEATURES = [
    "high_cost_low_coverage",
]

ALL_FEATURES = (
    COST_FEATURES
    + PROCEDURE_FEATURES
    + PLAN_FEATURES
    + TEMPORAL_FEATURES
    + PROVIDER_AGG_FEATURES
    + PATIENT_AGG_FEATURES
    + INTERACTION_FEATURES
)

# --- Model hyperparameters ---
XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "eval_metric": "logloss",
    "use_label_encoder": False,
}

ISOLATION_FOREST_PARAMS = {
    "n_estimators": 100,
    "contamination": 0.05,
    "random_state": 42,
}

# --- Triage thresholds ---
AUTO_APPROVE_CONFIDENCE = 0.9
PROVIDER_RISK_WEIGHTS = {
    "denial_rate": 0.35,
    "anomaly_rate": 0.35,
    "cost_variance": 0.30,
}

# --- Test/train split ---
TEST_SIZE = 0.2
RANDOM_STATE = 42
