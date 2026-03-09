# DentaML — Dental Claims Intelligence

ML pipeline for dental claim auto-triage: XGBoost classification, Isolation Forest anomaly detection, provider risk scoring, and automated triage workflows.

## Quick Start

```bash
# Install
pip install -e ".[dev]"

# Train models
python scripts/train_models.py

# Run triage pipeline
python scripts/run_triage.py

# Start API (port 8000)
make api

# Start dashboard (port 8501)
make dashboard

# Run tests
pytest tests/ -v
```

## Architecture

```
src/dentaml/
├── config/          Settings, constants, feature definitions
├── domain/          Enums, Pydantic models
├── data/            Loader, feature engineering, splitter
├── models/          XGBoost classifier, Isolation Forest, provider scorer
├── evaluation/      Metrics, report generation
├── pipeline/        Training + triage orchestration
├── api/             FastAPI endpoints
└── frontend/        Streamlit dashboard
```

## Docker

```bash
docker-compose up
# API → http://localhost:8000
# Dashboard → http://localhost:8501
```
