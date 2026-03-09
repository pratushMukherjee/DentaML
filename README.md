# DentaML — Dental Claims Intelligence Pipeline

An ML-powered pipeline that auto-triages dental insurance claims: predicts approval/denial with XGBoost, detects billing anomalies with Isolation Forest, scores provider risk, and routes claims through an automated triage workflow — deployed as a containerized microservice with an interactive Streamlit dashboard.

**Built for:** Delta Dental Applied AI Internship (Okemos, MI)
**Tech:** Python, XGBoost, scikit-learn, Isolation Forest, pandas, FastAPI, Streamlit, Docker, Pydantic, pytest

---

## What It Demonstrates

| Internship Requirement | How This Project Covers It |
|---|---|
| **Machine learning** | XGBoost binary classifier (approval/denial), Isolation Forest anomaly detector |
| **Data processing & feature engineering** | 30+ engineered features from raw claims — cost ratios, z-scores, procedure encoding, provider/patient aggregates |
| **Automation workflows** | End-to-end triage pipeline: ingest → classify → detect anomalies → score providers → apply rules → generate report |
| **Backend services & APIs** | FastAPI with 8 endpoints — `/predict`, `/anomaly`, `/provider`, `/triage`, `/health` |
| **Cloud-based / containerized** | Multi-stage Dockerfile + Docker Compose (API on 8000, dashboard on 8501) |
| **Software architecture & design patterns** | Clean architecture (domain/data/models/pipeline/api layers), Pydantic models, factory pattern |
| **Python, OOP, problem solving** | Type-hinted Python 3.11, 37 source files, 39 passing tests |

> See also: [Project 1 (DentaLens AI)](../project1/README.md) — covers RAG, conversational AI, multi-agent systems, LLMs, prompt engineering, LangChain, model evaluation, and responsible AI.

---

## Architecture

```
src/dentaml/
├── config/          Settings (Pydantic BaseSettings), constants, hyperparams
├── domain/          Enums (ClaimStatus, RiskLevel, TriageAction), Pydantic models
├── data/            CSV/JSON loader, 30+ feature engineering, stratified splitter
├── models/          XGBoost classifier, Isolation Forest, provider risk scorer, model registry
├── evaluation/      Classifier metrics (F1, ROC-AUC), anomaly metrics, report generator
├── pipeline/        Training pipeline + triage pipeline (THE AUTOMATION)
├── api/             FastAPI factory + routers (predict, anomaly, provider, triage)
└── frontend/        Streamlit dashboard (4 pages)
```

### ML Pipeline

```
Raw Claims CSV (1,200 rows, 15 columns)
        │
        ▼
Feature Engineering (30+ features)
   ├── Cost: overbill_ratio, payment_ratio, patient_burden, cost z-score, log(billed)
   ├── Procedure: category one-hot (8 cols), is_major, frequency
   ├── Plan: is_ppo, tier (Gold/Silver/Basic), expected_coverage_pct
   ├── Temporal: month, quarter, is_year_end
   ├── Provider aggregates: claim_count, denial_rate, avg_billed, anomaly_rate
   ├── Patient aggregates: claim_count, denial_rate, procedure_diversity
   └── Interactions: high_cost_low_coverage
        │
        ▼
Stratified Train/Test Split (80/20, preserving 5.6:1 class imbalance)
        │
        ├──► XGBoost Classifier (scale_pos_weight, 200 trees, depth 6)
        │         └── Predicts: approved / denied + confidence score
        │
        └──► Isolation Forest (contamination=0.05)
                  └── Detects: billing anomalies + explainable reasons
```

### Automated Triage Workflow

```
Incoming Claims
      │
      ▼
  Classify (XGBoost)────► Detect Anomalies (Isolation Forest)
      │                           │
      ▼                           ▼
  Score Providers (composite risk: denial + anomaly + cost variance)
      │
      ▼
  Apply Triage Rules:
      ├── AUTO-APPROVE:  confidence > 0.9 AND no anomaly AND provider not high-risk
      ├── MANUAL REVIEW: anomaly detected OR low confidence
      └── ESCALATE:      provider risk = high / critical
      │
      ▼
  Triage Report (JSON + dashboard visualization)
```

---

## Quick Start

```bash
# Requires Python 3.11
pip install -e ".[dev]"

# 1. Train all models (saves to models/)
python scripts/train_models.py

# 2. Run triage pipeline
python scripts/run_triage.py

# 3. Start API (port 8000)
make api

# 4. Start dashboard (port 8501, separate terminal)
make dashboard

# 5. Run tests (39 tests)
python -m pytest tests/ -v
```

## Docker

```bash
docker-compose up
# API      → http://localhost:8000
# Dashboard → http://localhost:8501
# Swagger   → http://localhost:8000/docs
```

---

## Dashboard Pages

| Page | What It Shows |
|---|---|
| **Model Performance** | Confusion matrix heatmap, precision/recall/F1/ROC-AUC cards, top-15 feature importance |
| **Anomaly Detection** | Billed amount vs anomaly score scatter, overbill distribution, flagged claims table |
| **Provider Risk** | Risk-ranked bar chart (color-coded), drill-down per provider with claims detail |
| **Triage Simulator** | Click "Run Triage" → see auto-approved/review/escalated breakdown with pie chart + decision tables |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict/claim` | Predict approval/denial for a single claim |
| `POST` | `/predict/batch` | Batch prediction |
| `POST` | `/anomaly/detect` | Run anomaly detection on all claims |
| `GET` | `/anomaly/summary` | Anomaly summary statistics |
| `GET` | `/provider/{id}/risk` | Risk score for a specific provider |
| `GET` | `/provider/ranking` | All providers ranked by risk |
| `POST` | `/triage/run` | Run full triage pipeline |
| `GET` | `/triage/reports` | Latest triage report summary |
| `GET` | `/health` | Health check |

---

## Test Coverage

```
39 tests (32 unit + 7 integration), all passing

Unit tests:
  - Feature engineering (13 tests): all 30+ features, edge cases, encodings
  - Domain models (7 tests): enums, Pydantic validation, report calculations
  - Claim classifier (4 tests): fit/predict, probabilities, feature importance
  - Anomaly detector (3 tests): detection, reasons, rate calculation
  - Provider scorer (5 tests): ranking, risk levels, anomaly flags

Integration tests:
  - Triage pipeline (3 tests): end-to-end run, valid actions, rates
  - API endpoints (4 tests): health, prediction, provider not-found, ranking
```
