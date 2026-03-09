"""Anomaly detection endpoints."""

from fastapi import APIRouter, HTTPException

from dentaml.data.feature_engineering import engineer_features, get_feature_matrix
from dentaml.data.loader import load_claims
from dentaml.models.model_registry import load_model

router = APIRouter()


@router.post("/detect")
async def detect_anomalies():
    """Run anomaly detection on all claims."""
    try:
        detector = load_model("anomaly_detector")
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not trained. Run training pipeline first.")

    df = load_claims()
    featured = engineer_features(df)
    results = detector.detect(featured)

    anomalies = [r.model_dump() for r in results if r.is_anomaly]
    return {
        "total_claims": len(df),
        "anomalies_found": len(anomalies),
        "anomaly_rate": round(len(anomalies) / len(df), 4) if len(df) > 0 else 0,
        "anomalies": anomalies,
    }


@router.get("/summary")
async def anomaly_summary():
    """Summary statistics of anomaly detection."""
    try:
        detector = load_model("anomaly_detector")
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not trained. Run training pipeline first.")

    df = load_claims()
    featured = engineer_features(df)
    results = detector.detect(featured)

    anomaly_claims = [r for r in results if r.is_anomaly]

    # Group by reason
    reason_counts: dict[str, int] = {}
    for r in anomaly_claims:
        for reason in r.reasons:
            key = reason.split("(")[0].strip()
            reason_counts[key] = reason_counts.get(key, 0) + 1

    return {
        "total_claims": len(df),
        "anomalies_found": len(anomaly_claims),
        "anomaly_rate": round(len(anomaly_claims) / len(df), 4) if len(df) > 0 else 0,
        "reason_breakdown": reason_counts,
    }
