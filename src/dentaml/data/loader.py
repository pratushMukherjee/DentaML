"""Data loading utilities for claims and provider data."""

import json
from pathlib import Path

import pandas as pd

from dentaml.config.settings import settings


def load_claims(path: Path | None = None) -> pd.DataFrame:
    """Load synthetic claims CSV into a DataFrame."""
    csv_path = path or settings.claims_csv
    df = pd.read_csv(csv_path)
    df["date_of_service"] = pd.to_datetime(df["date_of_service"])
    return df


def load_providers(path: Path | None = None) -> dict[str, dict]:
    """Load providers JSON into a dict keyed by provider_id."""
    json_path = path or settings.providers_json
    with open(json_path) as f:
        data = json.load(f)
    return {p["provider_id"]: p for p in data["providers"]}


def load_claims_for_training(path: Path | None = None) -> pd.DataFrame:
    """Load claims filtered to only approved/denied (binary classification)."""
    df = load_claims(path)
    return df[df["claim_status"].isin(["approved", "denied"])].copy()
