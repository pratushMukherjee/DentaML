"""Anomaly Detection page — scatter plot, flagged claims table."""

import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parents[4]
if str(_project_root / "src") not in sys.path:
    sys.path.insert(0, str(_project_root / "src"))

import pandas as pd
import plotly.express as px
import streamlit as st

BRAND_COLOR = "#41A928"

st.set_page_config(page_title="Anomaly Detection", page_icon="🔍", layout="wide")
st.title("🔍 Anomaly Detection")

try:
    from dentaml.data.feature_engineering import engineer_features
    from dentaml.data.loader import load_claims
    from dentaml.models.model_registry import load_model

    detector = load_model("anomaly_detector")
    df = load_claims()
    featured = engineer_features(df)
    results = detector.detect(featured)
except FileNotFoundError:
    st.warning("Models not trained. Run `python scripts/train_models.py` first.")
    st.stop()

# Add anomaly info to dataframe
featured["is_anomaly"] = [r.is_anomaly for r in results]
featured["anomaly_score"] = [r.anomaly_score for r in results]
featured["anomaly_label"] = featured["is_anomaly"].map({True: "Anomaly", False: "Normal"})

# --- Summary ---
n_anomalies = featured["is_anomaly"].sum()
col1, col2, col3 = st.columns(3)
col1.metric("Total Claims", len(featured))
col2.metric("Anomalies Detected", int(n_anomalies))
col3.metric("Anomaly Rate", f"{n_anomalies / len(featured):.1%}")

st.markdown("---")

# --- Scatter Plot ---
st.subheader("Billed Amount vs Anomaly Score")
fig = px.scatter(
    featured,
    x="billed_amount",
    y="anomaly_score",
    color="anomaly_label",
    color_discrete_map={"Normal": "#a0a0a0", "Anomaly": "#e74c3c"},
    hover_data=["claim_id", "procedure_code", "provider_id", "overbill_ratio"],
    opacity=0.7,
)
fig.update_layout(
    height=450,
    xaxis_title="Billed Amount ($)",
    yaxis_title="Anomaly Score (lower = more anomalous)",
)
st.plotly_chart(fig, use_container_width=True)

# --- Overbill Ratio Distribution ---
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Overbill Ratio Distribution")
    fig_hist = px.histogram(
        featured,
        x="overbill_ratio",
        color="anomaly_label",
        color_discrete_map={"Normal": BRAND_COLOR, "Anomaly": "#e74c3c"},
        nbins=30,
        barmode="overlay",
        opacity=0.7,
    )
    fig_hist.update_layout(height=300)
    st.plotly_chart(fig_hist, use_container_width=True)

with col_right:
    st.subheader("Anomalies by Procedure Category")
    anomaly_df = featured[featured["is_anomaly"]]
    if not anomaly_df.empty:
        cat_counts = anomaly_df["procedure_category"].value_counts()
        fig_pie = px.pie(
            values=cat_counts.values,
            names=cat_counts.index,
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_pie.update_layout(height=300)
        st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("No anomalies detected.")

# --- Flagged Claims Table ---
st.markdown("---")
st.subheader("Flagged Claims")

anomaly_table = featured[featured["is_anomaly"]][
    ["claim_id", "provider_id", "procedure_code", "billed_amount", "allowed_amount",
     "overbill_ratio", "cost_vs_procedure_mean", "anomaly_score"]
].sort_values("anomaly_score")

st.dataframe(anomaly_table, use_container_width=True, hide_index=True)
