"""XGBoost binary classifier for claim approval/denial."""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from dentaml.config.constants import ALL_FEATURES, XGBOOST_PARAMS
from dentaml.domain.enums import ClaimStatus
from dentaml.domain.models import ClaimPrediction


class ClaimClassifier:
    """Predicts whether a claim will be approved or denied."""

    def __init__(self, scale_pos_weight: float | None = None):
        params = XGBOOST_PARAMS.copy()
        if scale_pos_weight is not None:
            params["scale_pos_weight"] = scale_pos_weight
        self.model = XGBClassifier(**params)
        self._feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ClaimClassifier":
        """Train the classifier."""
        self._feature_names = [c for c in ALL_FEATURES if c in X.columns]
        self.model.fit(X[self._feature_names], y)
        return self

    def predict(self, X: pd.DataFrame) -> list[ClaimPrediction]:
        """Generate predictions with confidence scores."""
        X_feat = X[self._feature_names]
        proba = self.model.predict_proba(X_feat)
        importances = self.model.feature_importances_

        # Top 5 most important features
        top_idx = np.argsort(importances)[-5:][::-1]
        top_features = [(self._feature_names[i], float(importances[i])) for i in top_idx]

        results = []
        for i in range(len(X_feat)):
            deny_prob = float(proba[i, 1])
            approve_prob = float(proba[i, 0])

            if deny_prob > 0.5:
                status = ClaimStatus.DENIED
                confidence = deny_prob
            else:
                status = ClaimStatus.APPROVED
                confidence = approve_prob

            claim_id = X.iloc[i].get("claim_id", f"row-{i}") if "claim_id" in X.columns else f"row-{i}"
            results.append(
                ClaimPrediction(
                    claim_id=str(claim_id),
                    predicted_status=status,
                    confidence=round(confidence, 4),
                    top_features=top_features,
                )
            )
        return results

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Raw probability predictions."""
        return self.model.predict_proba(X[self._feature_names])

    @property
    def feature_importances(self) -> dict[str, float]:
        """Feature name → importance mapping."""
        return dict(zip(self._feature_names, self.model.feature_importances_))

    @property
    def feature_names(self) -> list[str]:
        return self._feature_names
