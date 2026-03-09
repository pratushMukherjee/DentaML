"""Provider Risk page — risk ranking + drill-down."""

import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parents[4]
if str(_project_root / "src") not in sys.path:
    sys.path.insert(0, str(_project_root / "src"))

import pandas as pd
import plotly.express as px
import streamlit as st

BRAND_COLOR = "#41A928"

st.set_page_config(page_title="Provider Risk", page_icon="⚠️", layout="wide")
st.title("⚠️ Provider Risk Scoring")

try:
    from dentaml.data.feature_engineering import engineer_features
    from dentaml.data.loader import load_claims, load_providers
    from dentaml.models.model_registry import load_model
    from dentaml.models.provider_scorer import ProviderScorer

    detector = load_model("anomaly_detector")
    df = load_claims()
    providers = load_providers()
    featured = engineer_features(df)
    anomaly_results = detector.detect(featured)
    anomaly_flags = pd.Series([a.is_anomaly for a in anomaly_results], index=df.index)

    scorer = ProviderScorer(providers)
    scores = scorer.score(df, anomaly_flags)
except FileNotFoundError:
    st.warning("Models not trained. Run `python scripts/train_models.py` first.")
    st.stop()

# --- Summary ---
risk_counts = {}
for s in scores:
    risk_counts[s.risk_level.value] = risk_counts.get(s.risk_level.value, 0) + 1

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Providers", len(scores))
col2.metric("Low Risk", risk_counts.get("low", 0))
col3.metric("Medium Risk", risk_counts.get("medium", 0))
col4.metric("High/Critical", risk_counts.get("high", 0) + risk_counts.get("critical", 0))

st.markdown("---")

# --- Risk Ranking Chart ---
st.subheader("Provider Risk Ranking")

score_df = pd.DataFrame([s.model_dump() for s in scores])
risk_colors = {"low": BRAND_COLOR, "medium": "#f39c12", "high": "#e74c3c", "critical": "#8b0000"}

fig = px.bar(
    score_df,
    x="composite_score",
    y="provider_name",
    color="risk_level",
    color_discrete_map=risk_colors,
    orientation="h",
    hover_data=["denial_rate", "anomaly_rate", "cost_variance", "total_claims"],
)
fig.update_layout(
    height=max(400, len(scores) * 25),
    yaxis=dict(autorange="reversed"),
    xaxis_title="Composite Risk Score",
    yaxis_title="",
)
st.plotly_chart(fig, use_container_width=True)

# --- Provider Detail Drill-down ---
st.markdown("---")
st.subheader("Provider Detail")

selected = st.selectbox(
    "Select a provider:",
    options=[s.provider_id for s in scores],
    format_func=lambda pid: f"{pid} — {next(s.provider_name for s in scores if s.provider_id == pid)}",
)

if selected:
    provider_score = next(s for s in scores if s.provider_id == selected)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Risk Level", provider_score.risk_level.value.upper())
    col2.metric("Denial Rate", f"{provider_score.denial_rate:.1%}")
    col3.metric("Anomaly Rate", f"{provider_score.anomaly_rate:.1%}")
    col4.metric("Total Claims", provider_score.total_claims)

    # Claims for this provider
    prov_claims = df[df["provider_id"] == selected][
        ["claim_id", "procedure_code", "billed_amount", "allowed_amount", "paid_amount", "claim_status"]
    ]
    st.dataframe(prov_claims, use_container_width=True, hide_index=True)
