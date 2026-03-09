"""Isolation Forest anomaly detector for billing anomalies."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from dentaml.config.constants import COST_FEATURES, ISOLATION_FOREST_PARAMS
from dentaml.domain.models import AnomalyResult


class AnomalyDetector:
    """Detects billing anomalies using Isolation Forest."""

    def __init__(self):
        self.model = IsolationForest(**ISOLATION_FOREST_PARAMS)
        self._feature_names: list[str] = []

    def fit(self, X: pd.DataFrame) -> "AnomalyDetector":
        """Train the anomaly detector on cost-related features."""
        self._feature_names = [c for c in COST_FEATURES if c in X.columns]
        self.model.fit(X[self._feature_names])
        return self

    def detect(self, X: pd.DataFrame) -> list[AnomalyResult]:
        """Detect anomalies and return results with explanations."""
        X_feat = X[self._feature_names]
        predictions = self.model.predict(X_feat)  # 1 = normal, -1 = anomaly
        scores = self.model.decision_function(X_feat)

        results = []
        for i in range(len(X_feat)):
            is_anomaly = predictions[i] == -1
            reasons = []

            if is_anomaly:
                row = X_feat.iloc[i]
                if "overbill_ratio" in row.index and row["overbill_ratio"] > 0.5:
                    reasons.append(
                        f"Overbill ratio {row['overbill_ratio']:.2f} (billed far above allowed)"
                    )
                if "cost_vs_procedure_mean" in row.index and abs(row["cost_vs_procedure_mean"]) > 2:
                    reasons.append(
                        f"Cost z-score {row['cost_vs_procedure_mean']:.2f} (unusual for procedure)"
                    )
                if "payment_ratio" in row.index and row["payment_ratio"] < 0.1:
                    reasons.append(f"Payment ratio {row['payment_ratio']:.2f} (very low payout)")
                if not reasons:
                    reasons.append("Unusual combination of cost features")

            claim_id = (
                str(X.iloc[i]["claim_id"]) if "claim_id" in X.columns else f"row-{i}"
            )
            results.append(
                AnomalyResult(
                    claim_id=claim_id,
                    is_anomaly=is_anomaly,
                    anomaly_score=float(scores[i]),
                    reasons=reasons,
                )
            )
        return results

    def anomaly_rate(self, X: pd.DataFrame) -> float:
        """Fraction of samples flagged as anomalies."""
        X_feat = X[self._feature_names]
        predictions = self.model.predict(X_feat)
        return float((predictions == -1).mean())

    @property
    def feature_names(self) -> list[str]:
        return self._feature_names
