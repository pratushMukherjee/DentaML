# DentaML — Interview Prep Guide

Questions an interviewer at Delta Dental would likely ask about this project, with detailed answers.

---

## 1. High-Level / "Tell Me About It"

### Q: Walk me through what DentaML does.

**A:** DentaML is an ML pipeline that automates dental insurance claim triage. It takes raw claims data — 1,200 claims with 15 columns — and does three things:

1. **Classifies** each claim as likely approved or denied using an XGBoost model
2. **Detects billing anomalies** using Isolation Forest (unsupervised) — things like a provider billing 3x above the procedure average
3. **Scores provider risk** using a composite metric (denial rate + anomaly rate + cost variance)

Then the triage pipeline combines all three to automatically route each claim: auto-approve if high confidence and no red flags, flag for manual review if something looks off, or escalate if the provider is high-risk. About 82% of claims get auto-approved, freeing human reviewers to focus on the 18% that actually need attention.

### Q: Why did you build this? What problem does it solve?

**A:** Insurance companies process millions of claims. Most are straightforward approvals, but reviewers spend time on every single one. DentaML automates the easy decisions so humans focus on edge cases — anomalous billing, borderline coverage, high-risk providers. It's the difference between reviewing 1,200 claims manually vs. reviewing 217.

For the Delta Dental internship specifically, I built this to demonstrate traditional ML, automation workflows, and data processing — skills that complement my other project (DentaLens) which covers the GenAI/RAG/LLM side.

### Q: How does this relate to your other project, DentaLens?

**A:** They cover different parts of the job description. DentaLens is the GenAI project — RAG, conversational AI, multi-agent systems, LangChain, prompt engineering. DentaML fills the gaps: traditional ML (XGBoost, scikit-learn), feature engineering, automation pipelines, and Docker. Together they cover every requirement in the internship posting. They also share the same synthetic claims dataset, so there's a coherent domain story — dental insurance — across both.

---

## 2. Machine Learning Decisions

### Q: Why XGBoost instead of logistic regression or a neural network?

**A:** Three reasons:

1. **Tabular data** — XGBoost consistently outperforms deep learning on structured/tabular datasets. There's well-known research on this (the "tabular data" benchmarks). My data is 30 numeric features, not images or text.
2. **Handles imbalance well** — XGBoost has a built-in `scale_pos_weight` parameter. My data has a 5.6:1 imbalance (807 approved vs 143 denied). I set `scale_pos_weight=5.6` so the model pays more attention to denied claims.
3. **Interpretability** — XGBoost gives feature importances out of the box. In insurance, you need to explain *why* a claim was flagged. A neural network would be a black box.

I considered logistic regression, but it can't capture non-linear interactions between features (e.g., high cost + low coverage plan + year-end timing). XGBoost handles those naturally through tree splits.

### Q: Why Isolation Forest for anomaly detection?

**A:** Anomaly detection is inherently unsupervised — I don't have labeled "this is fraud" data. Isolation Forest is ideal because:

1. **No labels needed** — it learns what "normal" looks like and flags outliers
2. **Efficient** — O(n log n), handles 1,200 rows instantly, scales to millions
3. **Tunable contamination** — I set `contamination=0.05` because the synthetic data has ~5% seeded anomalies. In production, you'd tune this based on historical fraud rates.
4. **Interpretable** — I can explain *why* something is anomalous by checking which cost features are extreme (overbill ratio, cost z-score, payment ratio).

Alternatives I considered: DBSCAN (but it's density-based, doesn't work well when anomalies have varied patterns), Autoencoders (overkill for 5 numeric features, harder to explain).

### Q: How do you handle the 5.6:1 class imbalance?

**A:** Multiple approaches:

1. **`scale_pos_weight=5.6`** in XGBoost — tells the model that each denied claim is worth 5.6 approved claims during training. This is mathematically equivalent to oversampling the minority class but more efficient.
2. **Stratified split** — my train/test split preserves the class ratio in both sets. Without this, you could get a test set with zero denied claims and artificially inflated accuracy.
3. **Evaluation metrics** — I don't rely on accuracy (which would be 85% by just predicting "approved" for everything). I track precision, recall, F1, and ROC-AUC. F1 is the primary metric because it balances precision and recall on the minority class.

If I had more data, I'd also consider SMOTE (synthetic oversampling) or cost-sensitive learning with custom loss functions.

### Q: Your F1 score is 0.23. Isn't that bad?

**A:** It's low, and I'm transparent about why: **the synthetic data has limited signal**. The claims were randomly generated — a denied claim doesn't have fundamentally different features from an approved one in this dataset. The billed amounts, procedure codes, and provider assignments don't follow real-world patterns where certain combinations actually predict denial.

In production with real Delta Dental data, I'd expect significantly higher performance because:
- Denied claims would have real patterns (out-of-network, exceeding annual max, non-covered procedures)
- More data (millions of claims vs. 1,200)
- Richer features (prior auth status, member history, network status)

The architecture and pipeline are production-ready — only the data quality limits the model performance. The ROC-AUC of 0.62 confirms the model is learning *something* (0.5 would be random), just not much.

### Q: How would you improve the model if you had real data?

**A:** Five things:

1. **Richer features** — prior authorization status, member benefit remaining, provider network tier, claim history sequence, diagnosis-procedure compatibility
2. **More data** — real claims would give millions of rows with genuine approval/denial patterns
3. **Feature selection** — use SHAP values to identify which of the 30+ features actually matter and drop noise
4. **Hyperparameter tuning** — Optuna or RandomizedSearchCV over learning rate, max depth, n_estimators, min_child_weight
5. **Ensemble** — stack XGBoost with LightGBM and a calibrated logistic regression, then blend predictions

---

## 3. Feature Engineering

### Q: Walk me through your feature engineering. Why those specific features?

**A:** I engineered 30+ features from 15 raw columns. The thinking behind each group:

**Cost ratios (5 features)** — The most predictive group. `overbill_ratio` = how much the provider charges above the allowed amount. `payment_ratio` = what percentage actually got paid. `cost_vs_procedure_mean` = z-score of this claim's cost vs. the average for that procedure code. These catch billing anomalies directly.

**Procedure features (10 features)** — One-hot encoded the 8 CDT procedure categories (diagnostic, preventive, restorative, etc.) because major procedures like crowns and root canals have different denial rates than cleanings. `is_major_procedure` flags high-cost procedures that get more scrutiny.

**Plan features (3 features)** — `is_ppo` (PPO vs HMO), `plan_tier` (Gold=2, Silver=1, Basic=0), `expected_coverage_pct` (85%/70%/50%). HMO Basic claims are more likely denied because of narrower coverage.

**Temporal (3 features)** — Month, quarter, `is_year_end`. Year-end claims spike because patients rush to use remaining benefits — this creates different approval patterns.

**Provider aggregates (4 features)** — Per-provider: total claim count, denial rate, average billed amount, anomaly rate. A provider with a 30% denial rate is very different from one with 5%.

**Patient aggregates (3 features)** — Per-patient: claim count, denial rate, procedure diversity. A patient with 15 claims in one year is more likely to hit annual maximums.

**Interactions (1 feature)** — `high_cost_low_coverage` = billed above 75th percentile AND coverage below 60%. This combination is a strong denial predictor.

### Q: Why z-scores instead of raw billed amounts?

**A:** A $950 crown is normal. A $950 cleaning is suspicious. Raw billed amount doesn't capture this — a $200 cleaning and a $200 extraction look the same. The z-score (`cost_vs_procedure_mean`) normalizes by procedure: it tells you "this claim costs 2.5 standard deviations above the mean *for this specific procedure*." That's what actually matters for anomaly detection.

### Q: How do you handle the provider aggregates without data leakage?

**A:** Good catch — this is a real concern. In the current implementation, provider aggregates are computed on the full dataset before the train/test split, which means the test set "knows" aggregate stats that include itself.

In production, I'd fix this by:
1. Computing aggregates only on the training set
2. Using a rolling/expanding window for temporal features
3. For new providers with no history, using the global average as a fallback

For this portfolio project, the leakage is minimal because aggregates are broad statistics (mean denial rate across 60 claims), not claim-specific.

---

## 4. Architecture & Engineering

### Q: Explain your project structure. Why separate layers?

**A:** Clean architecture with five layers:

1. **Domain** — Pure business logic. Enums (`ClaimStatus`, `RiskLevel`, `TriageAction`) and Pydantic models (`ClaimPrediction`, `AnomalyResult`, `TriageReport`). No dependencies on anything else.
2. **Data** — Loading, feature engineering, splitting. Depends only on domain + config.
3. **Models** — ML model wrappers. Each model (classifier, detector, scorer) is a class with `fit()` and `predict()`/`detect()`/`score()` methods. Easy to swap implementations.
4. **Pipeline** — Orchestration. The training pipeline and triage pipeline compose the data + model layers. This is where the automation lives.
5. **API/Frontend** — Thin layer that calls pipelines and returns results.

This matters because you can swap XGBoost for LightGBM by changing one file. You can add a new feature by editing `feature_engineering.py` without touching the models. The triage rules are separate from the ML models.

### Q: Why FastAPI instead of Flask?

**A:** Three reasons specific to ML applications:

1. **Pydantic integration** — Request/response validation with the same Pydantic models I use in the domain layer. No duplicate schemas.
2. **Async support** — Model inference can be CPU-heavy. FastAPI's async handlers prevent blocking while one request runs inference.
3. **Auto-generated OpenAPI docs** — Hit `/docs` and you get interactive Swagger UI. Important for demonstrating the API in interviews and for other teams to consume it.

### Q: How does the model registry work?

**A:** Simple but effective: `joblib.dump()` saves the model object, and a companion JSON file stores metadata (model type, timestamp, evaluation metrics). `load_model("claim_classifier")` reads both back.

In production, I'd use MLflow or a cloud model registry (SageMaker, Vertex AI) for versioning, lineage tracking, A/B testing. But for a portfolio project, joblib + JSON gets the point across without infrastructure overhead.

### Q: Why Docker?

**A:** Three reasons:

1. **Reproducibility** — "works on my machine" isn't acceptable. Docker ensures the same Python version, same dependencies, same behavior everywhere.
2. **Deployment readiness** — Delta Dental uses enterprise cloud infrastructure. A containerized app can deploy to ECS, EKS, Azure Container Apps, or GCP Cloud Run with minimal changes.
3. **Demonstrates the skill** — The job posting mentions "cloud-based systems." Docker + Compose shows I can containerize and orchestrate services.

The multi-stage Dockerfile keeps images small — the API and dashboard share a base layer but have different CMD entrypoints.

---

## 5. Triage Pipeline (The Automation)

### Q: Walk me through the triage pipeline step by step.

**A:** The triage pipeline is the core automation. Here's what happens when you call `pipeline.run()`:

1. **Load** — Read all claims from CSV and providers from JSON
2. **Feature engineering** — Transform 15 raw columns into 30+ ML features
3. **Classify** — XGBoost predicts approved/denied + confidence score for each claim
4. **Detect anomalies** — Isolation Forest flags unusual billing patterns with explanations
5. **Score providers** — Composite risk score based on their denial rate, anomaly rate, and cost variance
6. **Apply rules** — For each claim:
   - If provider is high/critical risk → **ESCALATE** (human must review)
   - If anomaly detected OR confidence < 0.9 → **MANUAL REVIEW**
   - If confidence > 0.9 AND no anomaly AND provider OK → **AUTO-APPROVE**
7. **Generate report** — TriageReport with counts, rates, and all individual decisions

The result: ~82% auto-approved, ~18% manual review, 0% escalated (no providers hit the high-risk threshold in synthetic data).

### Q: Why 0.9 as the auto-approve confidence threshold?

**A:** It's a business decision balancing efficiency vs. risk:

- **Too low (0.7)** — More auto-approvals, but you'd auto-approve claims that should have been reviewed. In insurance, a wrongly approved claim costs real money.
- **Too high (0.99)** — Very few auto-approvals, defeating the purpose of automation. Reviewers still see most claims.
- **0.9** — A reasonable sweet spot. The model is "very confident" at 90%+. In production, you'd A/B test different thresholds and track the false approval rate.

This threshold is a constant in `config/constants.py`, making it easy to adjust without code changes.

### Q: What happens when a new provider appears with no history?

**A:** Currently, the provider scorer computes stats from available data. A new provider with zero claims would have:
- `denial_rate = 0` (no denials yet)
- `anomaly_rate = 0` (no anomalies detected)
- `cost_variance` based on their single claim vs. global mean

So they'd default to **low risk**, which is appropriate — you don't penalize someone with no track record. Over time, as claims accumulate, their risk score updates. In production, I might add a "new provider" flag that triggers automatic review for the first N claims.

---

## 6. Testing

### Q: How did you test this? What's your testing strategy?

**A:** 39 tests across two levels:

**Unit tests (32):**
- Feature engineering: validates all 30+ features are created, checks value ranges (ratios between 0-1), verifies one-hot encoding, tests edge cases
- Domain models: Pydantic validation, enum values, calculated properties (auto_approve_rate)
- Classifier: fit/predict works, probabilities sum to 1, feature importances exist, top features in predictions
- Anomaly detector: detects anomalies, provides reasons, rate calculation
- Provider scorer: returns all providers, sorted by risk, uses provider names, handles anomaly flags

**Integration tests (7):**
- Triage pipeline: end-to-end run produces valid report, all actions are valid, counts sum to total
- API: health endpoint, predict returns 200/503, provider 404, ranking returns list

**Test fixture:** A 10-row DataFrame in `conftest.py` that mimics the real data structure — 8 approved, 2 denied, 2 providers, mix of procedure codes and plans. Small enough to be fast, realistic enough to test all code paths.

### Q: How would you add more tests?

**A:** Three areas I'd expand:

1. **Edge cases** — empty DataFrame, single claim, all denied, all same provider, missing columns
2. **Model performance tests** — assert that ROC-AUC > 0.55 on the test set (prevents regression if someone changes features or hyperparams)
3. **API load testing** — use `locust` to verify the API handles concurrent requests without crashing

---

## 7. Behavioral / Situational

### Q: What was the hardest part of building this?

**A:** Feature engineering — specifically deciding *which* features to create. With 15 raw columns, there are hundreds of possible derived features. I had to think about what actually matters in dental insurance:

- A high billed amount alone isn't suspicious — crowns cost $1,000. But a high billed amount *for a cleaning* is suspicious. That's why I used z-scores per procedure code instead of raw amounts.
- Provider behavior matters more in aggregate than per-claim. One denial is normal; a 30% denial rate isn't. That's why I added provider aggregates.

I also had to handle the provider aggregate data leakage problem carefully — computing aggregates before the train/test split technically leaks information, and I had to decide if it was acceptable for a portfolio project.

### Q: What would you do differently if you started over?

**A:** Three things:

1. **Better synthetic data** — I'd generate claims with realistic denial patterns (out-of-network, exceeded max, non-covered procedures) so the classifier has actual signal to learn from. Right now the F1 is low because the data is mostly random.
2. **SHAP explanations** — Instead of basic feature importances, I'd use SHAP values for per-prediction explanations. "This claim was denied because the overbill ratio was 2.3x normal" is more actionable than "overbill_ratio is the #1 feature globally."
3. **MLflow** — For model versioning, experiment tracking, and comparing runs. I used a simple joblib registry, but MLflow would be more professional.

### Q: How would you deploy this at Delta Dental scale?

**A:** The architecture is already containerized, so deployment is straightforward:

1. **Infrastructure** — Deploy API container to ECS/EKS behind a load balancer. Dashboard to a separate service.
2. **Data pipeline** — Replace CSV loading with a database connection (PostgreSQL) or streaming from a message queue (Kafka/SQS) for real-time claim processing.
3. **Model retraining** — Schedule weekly retraining with new claims data. Use MLflow to track model versions and roll back if metrics degrade.
4. **Monitoring** — Track prediction drift (are model predictions changing over time?), feature drift (are input distributions shifting?), and business metrics (false approval rate, reviewer workload).
5. **Security** — API authentication (OAuth2/JWT), encrypted model artifacts, audit logging for every triage decision (regulatory requirement in insurance).

### Q: How does this project show you can work in a team?

**A:** The architecture is team-friendly by design:

- **Clean separation** — A data scientist can work on `feature_engineering.py` while a backend engineer works on the API. No merge conflicts.
- **Config-driven** — Hyperparameters, thresholds, and feature lists are all in `constants.py`. A product manager can change the auto-approve threshold without touching model code.
- **Tests** — 39 tests mean you can refactor confidently. CI/CD would catch regressions immediately.
- **Documentation** — CLAUDE.md, README, docstrings, type hints. Someone can onboard to this project without me explaining it.

---

## 8. Delta Dental–Specific Questions

### Q: How is this relevant to dental insurance specifically?

**A:** Everything is domain-specific:

- **CDT procedure codes** — I mapped 19 real CDT codes (D0120, D2740, D4341, etc.) to 8 clinical categories. This is the same coding system Delta Dental uses.
- **Plan structures** — PPO Gold, PPO Silver, HMO Basic mirror real Delta Dental plan tiers with different coverage percentages.
- **Provider networks** — 20 Michigan-based providers (Okemos, Lansing, East Lansing) in PPO and HMO networks.
- **Anomaly patterns** — Overbilling, unusual procedure frequency, and cost outliers are real fraud indicators in dental insurance.

### Q: What do you know about Delta Dental's business?

**A:** Delta Dental of Michigan, Ohio, and Indiana is one of the largest dental plan administrators in the country. Part of the Delta Dental Plans Association, which operates two of the largest dental networks nationally. The company processes millions of claims across PPO and HMO plans. The Applied AI team is building enterprise-scale AI solutions — this internship focuses on GenAI, ML, and automation applied to real business problems in this claims processing space.

### Q: How would your project integrate with Delta Dental's existing systems?

**A:** The API-first design makes integration straightforward:

1. **Claims ingestion** — Replace CSV loading with a connection to Delta Dental's claims database or a message queue that receives new claims in real-time
2. **Triage output** — The triage decisions (auto-approve, review, escalate) would feed into the existing claims adjudication workflow — auto-approved claims skip the review queue
3. **Dashboard** — The Streamlit dashboard could be embedded in internal tooling or replaced with Delta Dental's existing BI platform (Tableau, Power BI) consuming the API
4. **Compliance** — Every triage decision includes a reason string and model confidence, providing the audit trail that insurance regulators require
