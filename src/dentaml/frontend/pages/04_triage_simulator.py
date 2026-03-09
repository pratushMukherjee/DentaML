"""Triage Simulator page — interactive triage run."""

import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parents[4]
if str(_project_root / "src") not in sys.path:
    sys.path.insert(0, str(_project_root / "src"))

import pandas as pd
import plotly.express as px
import streamlit as st

BRAND_COLOR = "#41A928"

st.set_page_config(page_title="Triage Simulator", page_icon="🚦", layout="wide")
st.title("🚦 Triage Simulator")
st.markdown("Run the automated triage pipeline and see real-time results.")

try:
    from dentaml.models.model_registry import load_model

    load_model("claim_classifier")
    models_ready = True
except FileNotFoundError:
    models_ready = False

if not models_ready:
    st.warning("Models not trained. Run `python scripts/train_models.py` first.")
    st.stop()

# --- Run button ---
if st.button("🚀 Run Triage Pipeline", type="primary", use_container_width=True):
    from dentaml.pipeline.triage_pipeline import TriagePipeline

    with st.spinner("Running triage pipeline..."):
        pipeline = TriagePipeline()
        report = pipeline.run()

    st.success(f"Triage complete! Run ID: {report.run_id}")

    # --- Summary metrics ---
    st.markdown("---")
    st.subheader("Results Summary")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Claims", report.total_claims)
    col2.metric("Auto-Approved", f"{report.auto_approved} ({report.auto_approve_rate:.1%})")
    col3.metric("Manual Review", report.manual_review)
    col4.metric("Escalated", report.escalated)

    # --- Pie chart ---
    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Triage Distribution")
        fig_pie = px.pie(
            values=[report.auto_approved, report.manual_review, report.escalated],
            names=["Auto-Approved", "Manual Review", "Escalated"],
            color_discrete_sequence=[BRAND_COLOR, "#f39c12", "#e74c3c"],
        )
        fig_pie.update_layout(height=350)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        st.subheader("Action Breakdown by Reason")
        reasons = {}
        for d in report.decisions:
            key = d.action.value
            reasons[key] = reasons.get(key, 0) + 1
        reason_df = pd.DataFrame(
            [{"Action": k, "Count": v} for k, v in reasons.items()]
        )
        fig_bar = px.bar(
            reason_df,
            x="Action",
            y="Count",
            color="Action",
            color_discrete_map={
                "auto_approve": BRAND_COLOR,
                "manual_review": "#f39c12",
                "escalate": "#e74c3c",
            },
        )
        fig_bar.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    # --- Decisions table ---
    st.markdown("---")
    st.subheader("Triage Decisions")

    tab_approve, tab_review, tab_escalate = st.tabs(
        ["✅ Auto-Approved", "🔍 Manual Review", "🚨 Escalated"]
    )

    decisions_data = []
    for d in report.decisions:
        decisions_data.append(
            {
                "Claim ID": d.claim_id,
                "Action": d.action.value,
                "Confidence": d.prediction.confidence,
                "Is Anomaly": d.anomaly.is_anomaly,
                "Reason": d.reason,
            }
        )
    decisions_df = pd.DataFrame(decisions_data)

    with tab_approve:
        approved = decisions_df[decisions_df["Action"] == "auto_approve"]
        st.dataframe(approved, use_container_width=True, hide_index=True)

    with tab_review:
        review = decisions_df[decisions_df["Action"] == "manual_review"]
        st.dataframe(review, use_container_width=True, hide_index=True)

    with tab_escalate:
        escalated = decisions_df[decisions_df["Action"] == "escalate"]
        if escalated.empty:
            st.info("No claims escalated in this run.")
        else:
            st.dataframe(escalated, use_container_width=True, hide_index=True)
else:
    st.info("Click the button above to run the triage pipeline.")
