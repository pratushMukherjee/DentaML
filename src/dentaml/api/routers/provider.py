"""Provider risk endpoints."""

from fastapi import APIRouter, HTTPException

from dentaml.data.feature_engineering import engineer_features
from dentaml.data.loader import load_claims, load_providers
from dentaml.models.model_registry import load_model
from dentaml.models.provider_scorer import ProviderScorer

router = APIRouter()


@router.get("/{provider_id}/risk")
async def provider_risk(provider_id: str):
    """Get risk score for a specific provider."""
    providers = load_providers()
    if provider_id not in providers:
        raise HTTPException(status_code=404, detail=f"Provider {provider_id} not found")

    df = load_claims()
    try:
        detector = load_model("anomaly_detector")
        featured = engineer_features(df)
        anomaly_results = detector.detect(featured)
        import pandas as pd
        anomaly_flags = pd.Series([a.is_anomaly for a in anomaly_results], index=df.index)
    except FileNotFoundError:
        anomaly_flags = None

    scorer = ProviderScorer(providers)
    scores = scorer.score(df, anomaly_flags)

    for s in scores:
        if s.provider_id == provider_id:
            return s.model_dump()

    raise HTTPException(status_code=404, detail=f"No claims found for provider {provider_id}")


@router.get("/ranking")
async def provider_ranking():
    """Get all providers ranked by risk score."""
    providers = load_providers()
    df = load_claims()

    try:
        detector = load_model("anomaly_detector")
        featured = engineer_features(df)
        anomaly_results = detector.detect(featured)
        import pandas as pd
        anomaly_flags = pd.Series([a.is_anomaly for a in anomaly_results], index=df.index)
    except FileNotFoundError:
        anomaly_flags = None

    scorer = ProviderScorer(providers)
    scores = scorer.score(df, anomaly_flags)

    return [s.model_dump() for s in scores]
