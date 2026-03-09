"""Composite provider risk scoring."""

import numpy as np
import pandas as pd

from dentaml.config.constants import PROVIDER_RISK_WEIGHTS
from dentaml.domain.enums import RiskLevel
from dentaml.domain.models import ProviderRiskScore


class ProviderScorer:
    """Scores provider risk using denial rate, anomaly rate, and cost variance."""

    def __init__(self, providers: dict[str, dict] | None = None):
        self._providers = providers or {}

    def score(
        self,
        claims_df: pd.DataFrame,
        anomaly_flags: pd.Series | None = None,
    ) -> list[ProviderRiskScore]:
        """Compute composite risk scores for all providers in the data."""
        df = claims_df.copy()

        if anomaly_flags is not None:
            df["is_anomaly"] = anomaly_flags
        elif "is_anomaly" not in df.columns:
            df["is_anomaly"] = False

        provider_stats = df.groupby("provider_id").agg(
            total_claims=("claim_id", "count"),
            denial_rate=("claim_status", lambda x: (x == "denied").mean()),
            anomaly_rate=("is_anomaly", "mean"),
            avg_billed=("billed_amount", "mean"),
            std_billed=("billed_amount", "std"),
        )

        # Cost variance: normalized std/mean (coefficient of variation)
        global_mean = df["billed_amount"].mean()
        provider_stats["cost_variance"] = (
            (provider_stats["avg_billed"] - global_mean).abs() / global_mean
        )

        results = []
        for provider_id, row in provider_stats.iterrows():
            # Composite score (weighted sum, clipped to [0, 1])
            w = PROVIDER_RISK_WEIGHTS
            composite = (
                w["denial_rate"] * min(row["denial_rate"] / 0.3, 1.0)
                + w["anomaly_rate"] * min(row["anomaly_rate"] / 0.15, 1.0)
                + w["cost_variance"] * min(row["cost_variance"] / 1.0, 1.0)
            )
            composite = float(np.clip(composite, 0.0, 1.0))

            # Classify risk level
            if composite >= 0.75:
                risk_level = RiskLevel.CRITICAL
            elif composite >= 0.50:
                risk_level = RiskLevel.HIGH
            elif composite >= 0.25:
                risk_level = RiskLevel.MEDIUM
            else:
                risk_level = RiskLevel.LOW

            provider_name = self._providers.get(str(provider_id), {}).get(
                "name", str(provider_id)
            )

            results.append(
                ProviderRiskScore(
                    provider_id=str(provider_id),
                    provider_name=provider_name,
                    risk_level=risk_level,
                    composite_score=round(composite, 4),
                    denial_rate=round(float(row["denial_rate"]), 4),
                    anomaly_rate=round(float(row["anomaly_rate"]), 4),
                    cost_variance=round(float(row["cost_variance"]), 4),
                    total_claims=int(row["total_claims"]),
                )
            )

        results.sort(key=lambda x: x.composite_score, reverse=True)
        return results
