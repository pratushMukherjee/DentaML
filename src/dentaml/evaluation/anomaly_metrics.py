"""Anomaly detection evaluation metrics."""

import numpy as np


def compute_anomaly_metrics(
    predictions: np.ndarray,
    total_samples: int,
    expected_contamination: float = 0.05,
) -> dict:
    """Compute anomaly detection metrics.

    Args:
        predictions: Array of -1 (anomaly) and 1 (normal).
        total_samples: Total number of samples.
        expected_contamination: Expected fraction of anomalies.
    """
    n_anomalies = int((predictions == -1).sum())
    actual_rate = n_anomalies / total_samples if total_samples > 0 else 0.0

    return {
        "total_samples": total_samples,
        "anomalies_detected": n_anomalies,
        "detection_rate": round(actual_rate, 4),
        "expected_rate": expected_contamination,
        "rate_ratio": round(actual_rate / expected_contamination, 2) if expected_contamination > 0 else 0.0,
    }
