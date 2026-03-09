"""Integration tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

from dentaml.api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    return TestClient(app)


class TestHealthEndpoint:
    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "dentaml"


class TestPredictEndpoints:
    def test_predict_claim_without_model(self, client):
        """Should return 503 if models not trained."""
        claim = {
            "claim_id": "CLM-TEST",
            "provider_id": "PROV-001",
            "procedure_code": "D0120",
            "billed_amount": 85.0,
            "allowed_amount": 70.0,
            "paid_amount": 70.0,
            "patient_responsibility": 0.0,
            "plan_id": "DD-PPO-GOLD-2024",
            "date_of_service": "2024-06-15",
        }
        response = client.post("/predict/claim", json=claim)
        # Either 200 (model exists) or 503 (no model)
        assert response.status_code in (200, 503)


class TestProviderEndpoints:
    def test_provider_not_found(self, client):
        response = client.get("/provider/PROV-999/risk")
        assert response.status_code == 404

    def test_provider_ranking(self, client):
        response = client.get("/provider/ranking")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
