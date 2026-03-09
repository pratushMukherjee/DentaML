"""Training pipeline: load → features → split → train → evaluate → save."""

import logging

import numpy as np
import pandas as pd

from dentaml.data.feature_engineering import engineer_features, get_feature_matrix
from dentaml.data.loader import load_claims_for_training, load_providers
from dentaml.data.splitter import stratified_split
from dentaml.evaluation.anomaly_metrics import compute_anomaly_metrics
from dentaml.evaluation.classifier_metrics import compute_classifier_metrics
from dentaml.evaluation.report_generator import generate_json_report, generate_markdown_report
from dentaml.models.anomaly_detector import AnomalyDetector
from dentaml.models.claim_classifier import ClaimClassifier
from dentaml.models.model_registry import save_model
from dentaml.models.provider_scorer import ProviderScorer

logger = logging.getLogger(__name__)


class TrainingPipeline:
    """Orchestrates the full model training workflow."""

    def __init__(self):
        self.classifier: ClaimClassifier | None = None
        self.anomaly_detector: AnomalyDetector | None = None
        self.provider_scorer: ProviderScorer | None = None
        self.metrics: dict = {}

    def run(self) -> dict:
        """Execute the complete training pipeline."""
        logger.info("Starting training pipeline...")

        # 1. Load data
        logger.info("Loading claims data...")
        df = load_claims_for_training()
        providers = load_providers()
        logger.info(f"Loaded {len(df)} claims (approved/denied only)")

        # 2. Feature engineering
        logger.info("Engineering features...")
        df_features = engineer_features(df)
        X = get_feature_matrix(df_features)
        y = df_features["target"]

        # 3. Stratified split
        logger.info("Splitting data...")
        train_idx, test_idx = stratified_split(df_features)
        X_train = X.loc[train_idx.index]
        X_test = X.loc[test_idx.index]
        y_train = y.loc[train_idx.index]
        y_test = y.loc[test_idx.index]

        # 4. Train classifier
        logger.info("Training XGBoost classifier...")
        imbalance_ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        self.classifier = ClaimClassifier(scale_pos_weight=imbalance_ratio)
        self.classifier.fit(X_train, y_train)

        # 5. Evaluate classifier
        y_pred = self.classifier.model.predict(X_test[self.classifier.feature_names])
        y_proba = self.classifier.predict_proba(X_test)[:, 1]
        classifier_metrics = compute_classifier_metrics(
            y_test.values, y_pred, y_proba
        )
        self.metrics["classifier"] = classifier_metrics
        logger.info(
            f"Classifier — F1: {classifier_metrics['f1']:.4f}, "
            f"ROC-AUC: {classifier_metrics.get('roc_auc', 'N/A')}"
        )

        # 6. Train anomaly detector
        logger.info("Training Isolation Forest...")
        self.anomaly_detector = AnomalyDetector()
        self.anomaly_detector.fit(X_train)

        # Evaluate anomaly detector
        anomaly_preds = self.anomaly_detector.model.predict(
            X_test[self.anomaly_detector.feature_names]
        )
        anomaly_metrics = compute_anomaly_metrics(anomaly_preds, len(X_test))
        self.metrics["anomaly_detector"] = anomaly_metrics
        logger.info(
            f"Anomaly detector — detected {anomaly_metrics['anomalies_detected']} "
            f"({anomaly_metrics['detection_rate']:.1%})"
        )

        # 7. Score providers
        logger.info("Scoring providers...")
        self.provider_scorer = ProviderScorer(providers)
        provider_scores = self.provider_scorer.score(df)
        high_risk = [s for s in provider_scores if s.risk_level.value in ("high", "critical")]
        self.metrics["provider_scoring"] = {
            "total_providers": len(provider_scores),
            "high_risk_providers": len(high_risk),
        }
        logger.info(f"Provider scoring — {len(high_risk)} high/critical risk out of {len(provider_scores)}")

        # 8. Save models
        logger.info("Saving models...")
        save_model(self.classifier, "claim_classifier", classifier_metrics)
        save_model(self.anomaly_detector, "anomaly_detector", anomaly_metrics)
        save_model(self.provider_scorer, "provider_scorer")

        # 9. Generate reports
        logger.info("Generating reports...")
        from dentaml.config.settings import settings

        reports_dir = settings.models_path
        generate_json_report(self.metrics, "training", reports_dir)
        generate_markdown_report(self.metrics, "training", reports_dir)

        logger.info("Training pipeline complete!")
        return self.metrics
