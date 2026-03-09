"""Claim prediction endpoints."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from dentaml.data.feature_engineering import engineer_features, get_feature_matrix
from dentaml.data.loader import load_claims
from dentaml.models.model_registry import load_model

router = APIRouter()


class ClaimInput(BaseModel):
    """Single claim input for prediction."""
    claim_id: str
    provider_id: str
    procedure_code: str
    billed_amount: float
    allowed_amount: float
    paid_amount: float
    patient_responsibility: float
    claim_status: str = "submitted"
    plan_id: str = "DD-PPO-GOLD-2024"
    date_of_service: str = "2024-06-15"
    patient_id: str = "PAT-0001"
    procedure_description: str = ""
    tooth_number: str | None = None
    surface: str | None = None
    diagnosis_code: str | None = None


class BatchInput(BaseModel):
    """Batch of claims for prediction."""
    claims: list[ClaimInput]


@router.post("/claim")
async def predict_claim(claim: ClaimInput):
    """Predict approval/denial for a single claim."""
    try:
        classifier = load_model("claim_classifier")
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not trained. Run training pipeline first.")

    import pandas as pd
    df = pd.DataFrame([claim.model_dump()])
    df["date_of_service"] = pd.to_datetime(df["date_of_service"])

    # Need surrounding data for aggregates
    full_df = load_claims()
    combined = pd.concat([full_df, df], ignore_index=True)
    featured = engineer_features(combined)

    # Get prediction for the last row (our input)
    predictions = classifier.predict(featured.tail(1))
    return predictions[0].model_dump()


@router.post("/batch")
async def predict_batch(batch: BatchInput):
    """Predict approval/denial for a batch of claims."""
    try:
        classifier = load_model("claim_classifier")
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not trained. Run training pipeline first.")

    import pandas as pd
    df = pd.DataFrame([c.model_dump() for c in batch.claims])
    df["date_of_service"] = pd.to_datetime(df["date_of_service"])

    full_df = load_claims()
    combined = pd.concat([full_df, df], ignore_index=True)
    featured = engineer_features(combined)

    predictions = classifier.predict(featured.tail(len(batch.claims)))
    return [p.model_dump() for p in predictions]
