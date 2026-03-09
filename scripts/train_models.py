"""CLI entry point for training all models."""

import logging
import sys
from pathlib import Path

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dentaml.pipeline.training_pipeline import TrainingPipeline


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    pipeline = TrainingPipeline()
    metrics = pipeline.run()

    print("\n" + "=" * 60)
    print("TRAINING RESULTS")
    print("=" * 60)

    clf = metrics.get("classifier", {})
    print(f"\nClassifier (XGBoost):")
    print(f"  Accuracy:  {clf.get('accuracy', 0):.4f}")
    print(f"  Precision: {clf.get('precision', 0):.4f}")
    print(f"  Recall:    {clf.get('recall', 0):.4f}")
    print(f"  F1 Score:  {clf.get('f1', 0):.4f}")
    print(f"  ROC-AUC:   {clf.get('roc_auc', 'N/A')}")

    anom = metrics.get("anomaly_detector", {})
    print(f"\nAnomaly Detector (Isolation Forest):")
    print(f"  Anomalies detected: {anom.get('anomalies_detected', 0)}")
    print(f"  Detection rate:     {anom.get('detection_rate', 0):.4f}")
    print(f"  Expected rate:      {anom.get('expected_rate', 0):.4f}")

    prov = metrics.get("provider_scoring", {})
    print(f"\nProvider Risk Scoring:")
    print(f"  Total providers:    {prov.get('total_providers', 0)}")
    print(f"  High/Critical risk: {prov.get('high_risk_providers', 0)}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
