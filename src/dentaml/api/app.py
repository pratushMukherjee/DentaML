"""FastAPI application factory for DentaML."""

from fastapi import FastAPI

from dentaml.api.routers import anomaly, predict, provider, triage


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="DentaML API",
        description="Dental claims ML pipeline — classification, anomaly detection, provider risk, triage",
        version="0.1.0",
    )

    app.include_router(predict.router, prefix="/predict", tags=["Prediction"])
    app.include_router(anomaly.router, prefix="/anomaly", tags=["Anomaly Detection"])
    app.include_router(provider.router, prefix="/provider", tags=["Provider Risk"])
    app.include_router(triage.router, prefix="/triage", tags=["Triage"])

    @app.get("/health")
    async def health():
        return {"status": "healthy", "service": "dentaml"}

    return app
