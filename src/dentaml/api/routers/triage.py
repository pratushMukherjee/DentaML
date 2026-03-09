"""Triage pipeline endpoints."""

from fastapi import APIRouter, HTTPException

from dentaml.pipeline.triage_pipeline import TriagePipeline

router = APIRouter()

# Cache the pipeline instance
_pipeline: TriagePipeline | None = None


def _get_pipeline() -> TriagePipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = TriagePipeline()
        try:
            _pipeline.load_models()
        except FileNotFoundError:
            raise HTTPException(status_code=503, detail="Models not trained. Run training pipeline first.")
    return _pipeline


@router.post("/run")
async def run_triage():
    """Run the full triage pipeline on all claims."""
    pipeline = _get_pipeline()
    report = pipeline.run()

    return {
        "run_id": report.run_id,
        "timestamp": report.timestamp.isoformat(),
        "total_claims": report.total_claims,
        "auto_approved": report.auto_approved,
        "manual_review": report.manual_review,
        "escalated": report.escalated,
        "auto_approve_rate": round(report.auto_approve_rate, 4),
        "decisions": [d.model_dump() for d in report.decisions[:50]],
    }


@router.get("/reports")
async def list_reports():
    """List summary of latest triage run."""
    pipeline = _get_pipeline()
    report = pipeline.run()

    return {
        "run_id": report.run_id,
        "timestamp": report.timestamp.isoformat(),
        "summary": {
            "total_claims": report.total_claims,
            "auto_approved": report.auto_approved,
            "manual_review": report.manual_review,
            "escalated": report.escalated,
            "auto_approve_rate": round(report.auto_approve_rate, 4),
        },
    }
