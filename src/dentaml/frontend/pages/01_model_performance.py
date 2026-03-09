"""Model Performance page — confusion matrix, ROC curve, F1 cards, feature importance."""

import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parents[4]
if str(_project_root / "src") not in sys.path:
    sys.path.insert(0, str(_project_root / "src"))

import json

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BRAND_COLOR = "#41A928"

st.set_page_config(page_title="Model Performance", page_icon="📊", layout="wide")
st.title("📊 Model Performance")

# Load training report
reports_dir = _project_root / "models"
report_path = reports_dir / "training_report.json"

if not report_path.exists():
    st.warning("No training report found. Run `python scripts/train_models.py` first.")
    st.stop()

with open(report_path) as f:
    report = json.load(f)

metrics = report.get("metrics", {})
clf_metrics = metrics.get("classifier", {})
anom_metrics = metrics.get("anomaly_detector", {})

# --- Metric cards ---
st.subheader("Classification Metrics")
col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Accuracy", f"{clf_metrics.get('accuracy', 0):.4f}")
col2.metric("Precision", f"{clf_metrics.get('precision', 0):.4f}")
col3.metric("Recall", f"{clf_metrics.get('recall', 0):.4f}")
col4.metric("F1 Score", f"{clf_metrics.get('f1', 0):.4f}")
roc_auc = clf_metrics.get("roc_auc")
col5.metric("ROC-AUC", f"{roc_auc:.4f}" if roc_auc else "N/A")

st.markdown("---")

# --- Confusion Matrix ---
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Confusion Matrix")
    cm = clf_metrics.get("confusion_matrix", [[0, 0], [0, 0]])
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Predicted Approved", "Predicted Denied"],
            y=["Actual Approved", "Actual Denied"],
            colorscale=[[0, "#f0f4f8"], [1, BRAND_COLOR]],
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 20},
            showscale=False,
        )
    )
    fig_cm.update_layout(height=350, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_cm, use_container_width=True)

# --- Feature Importance ---
with col_right:
    st.subheader("Feature Importance")
    try:
        from dentaml.models.model_registry import load_model

        classifier = load_model("claim_classifier")
        importances = classifier.feature_importances
        sorted_feats = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:15]

        fig_fi = px.bar(
            x=[v for _, v in sorted_feats],
            y=[k for k, _ in sorted_feats],
            orientation="h",
            labels={"x": "Importance", "y": "Feature"},
            color_discrete_sequence=[BRAND_COLOR],
        )
        fig_fi.update_layout(height=350, margin=dict(l=20, r=20, t=20, b=20), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_fi, use_container_width=True)
    except Exception:
        st.info("Train models first to see feature importance.")

# --- Anomaly Detector Stats ---
st.markdown("---")
st.subheader("Anomaly Detector")
col1, col2, col3 = st.columns(3)
col1.metric("Anomalies Detected", anom_metrics.get("anomalies_detected", 0))
col2.metric("Detection Rate", f"{anom_metrics.get('detection_rate', 0):.4f}")
col3.metric("Expected Rate", f"{anom_metrics.get('expected_rate', 0):.4f}")
