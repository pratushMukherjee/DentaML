# DentaML — Project Context for Claude Code

## What This Is
ML pipeline for dental claim auto-triage: predicts approval/denial with XGBoost, detects billing anomalies with Isolation Forest, scores provider risk, and generates triage reports. Built as a portfolio project targeting the **Delta Dental Applied AI Internship (JR101158, Okemos MI)**.

## GitHub
https://github.com/pratushMukherjee/DentaLens-AI (project2/ subfolder)

## How to Run
```bash
# Uses same venv as project1 (Python 3.11)
source ../.venv/Scripts/activate
pip install -e ".[dev]"

# Train models (saves to models/)
python scripts/train_models.py

# Run triage pipeline
python scripts/run_triage.py

# Start API (port 8000)
make api

# Start dashboard (port 8501)
make dashboard

# Run tests
python -m pytest tests/ -v

# Docker
docker-compose up
```

## Architecture
- **Frontend:** Streamlit (app.py + 4 pages) at `src/dentaml/frontend/`
- **API:** FastAPI at `src/dentaml/api/` — routes: /predict, /anomaly, /provider, /triage, /health
- **Models:** XGBoost classifier, Isolation Forest, Provider scorer at `src/dentaml/models/`
- **Pipeline:** Training pipeline + Triage pipeline at `src/dentaml/pipeline/`
- **Data:** Feature engineering (30+ features), loader, splitter at `src/dentaml/data/`
- **Evaluation:** Classifier metrics, anomaly metrics, report generator at `src/dentaml/evaluation/`

## Key Design Decisions
- scale_pos_weight for 5.6:1 class imbalance (807 approved vs 143 denied)
- Isolation Forest contamination=0.05 (matches ~5% seeded anomaly rate in data)
- Provider risk = weighted composite (35% denial rate + 35% anomaly rate + 30% cost variance)
- Triage rules: auto-approve >0.9 confidence + no anomaly; escalate if provider high/critical risk
- Brand color #41A928 (same as project1 for consistency)
- Feature engineering creates 30+ features from 15 raw columns

## Data
- `data/claims/synthetic_claims.csv` — 1,200 claims (same as project1)
- `data/claims/providers.json` — 20 providers

## Important Files
- `src/dentaml/config/constants.py` — CDT maps, feature lists, hyperparams, thresholds
- `src/dentaml/data/feature_engineering.py` — 30+ engineered features
- `src/dentaml/models/claim_classifier.py` — XGBoost binary classifier
- `src/dentaml/models/anomaly_detector.py` — Isolation Forest with explanations
- `src/dentaml/pipeline/triage_pipeline.py` — The automation workflow
- `src/dentaml/pipeline/training_pipeline.py` — Orchestrates full training

## Skills Demonstrated (fills gaps from project1)
- Traditional ML: XGBoost, Isolation Forest, scikit-learn
- Feature engineering: 30+ features from raw data
- Automation workflows: triage pipeline (ingest → classify → detect → score → route)
- Cloud-readiness: Docker, docker-compose
- Data processing: pandas, stratified splitting, z-scores
