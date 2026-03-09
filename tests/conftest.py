"""Shared test fixtures for DentaML."""

import sys
from pathlib import Path

import pandas as pd
import pytest

# Ensure src is on path
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root / "src"))


@pytest.fixture
def sample_claims_df() -> pd.DataFrame:
    """Small DataFrame mimicking synthetic_claims.csv for unit tests."""
    return pd.DataFrame(
        {
            "claim_id": [f"CLM-{i:06d}" for i in range(1, 11)],
            "patient_id": ["PAT-0001"] * 5 + ["PAT-0002"] * 5,
            "provider_id": ["PROV-001"] * 4 + ["PROV-002"] * 6,
            "procedure_code": [
                "D0120",
                "D1110",
                "D2740",
                "D4341",
                "D7140",
                "D0150",
                "D3310",
                "D2391",
                "D8080",
                "D5110",
            ],
            "procedure_description": [
                "Periodic exam",
                "Adult cleaning",
                "Crown",
                "Scaling",
                "Extraction",
                "Comprehensive exam",
                "Root canal anterior",
                "Composite filling",
                "Orthodontics",
                "Complete denture upper",
            ],
            "date_of_service": pd.to_datetime(
                [
                    "2024-01-15",
                    "2024-03-20",
                    "2024-06-10",
                    "2024-09-05",
                    "2024-11-12",
                    "2024-02-28",
                    "2024-04-15",
                    "2024-07-22",
                    "2024-10-30",
                    "2024-12-01",
                ]
            ),
            "billed_amount": [
                85.0,
                120.0,
                950.0,
                280.0,
                200.0,
                95.0,
                750.0,
                190.0,
                4500.0,
                1800.0,
            ],
            "allowed_amount": [
                70.0,
                100.0,
                800.0,
                240.0,
                170.0,
                80.0,
                620.0,
                160.0,
                3800.0,
                1500.0,
            ],
            "paid_amount": [
                70.0,
                100.0,
                680.0,
                200.0,
                140.0,
                40.0,
                0.0,
                130.0,
                0.0,
                750.0,
            ],
            "patient_responsibility": [
                0.0,
                0.0,
                120.0,
                40.0,
                30.0,
                40.0,
                620.0,
                30.0,
                3800.0,
                750.0,
            ],
            "claim_status": [
                "approved",
                "approved",
                "approved",
                "approved",
                "approved",
                "approved",
                "denied",
                "approved",
                "denied",
                "approved",
            ],
            "plan_id": [
                "DD-PPO-GOLD-2024",
                "DD-PPO-GOLD-2024",
                "DD-PPO-GOLD-2024",
                "DD-PPO-SILVER-2024",
                "DD-PPO-SILVER-2024",
                "DD-HMO-BASIC-2024",
                "DD-HMO-BASIC-2024",
                "DD-PPO-GOLD-2024",
                "DD-HMO-BASIC-2024",
                "DD-PPO-SILVER-2024",
            ],
            "tooth_number": [None] * 10,
            "surface": [None] * 10,
            "diagnosis_code": [None] * 10,
        }
    )
