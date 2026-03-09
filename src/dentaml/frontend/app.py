"""DentaML Dashboard — Streamlit entry point."""

import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parents[3]
if str(_project_root / "src") not in sys.path:
    sys.path.insert(0, str(_project_root / "src"))

import streamlit as st

BRAND_COLOR = "#41A928"

st.set_page_config(
    page_title="DentaML — Claims Intelligence",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
        .stApp {{ }}
        [data-testid="stSidebar"] {{
            background-color: #f0f4f8;
        }}
        .metric-card {{
            background: white;
            border-radius: 8px;
            padding: 16px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.12);
            text-align: center;
        }}
        .metric-value {{
            font-size: 2rem;
            font-weight: bold;
            color: {BRAND_COLOR};
        }}
        .metric-label {{
            font-size: 0.9rem;
            color: #666;
        }}
        h1 {{
            color: {BRAND_COLOR};
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🦷 DentaML — Claims Intelligence Dashboard")
st.markdown("ML-powered dental claims triage: classification, anomaly detection, and provider risk scoring.")

st.markdown("---")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-value">📊</div>
            <div class="metric-label">Model Performance</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/01_model_performance.py", label="View →")

with col2:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-value">🔍</div>
            <div class="metric-label">Anomaly Detection</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/02_anomaly_detection.py", label="View →")

with col3:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-value">⚠️</div>
            <div class="metric-label">Provider Risk</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/03_provider_risk.py", label="View →")

with col4:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-value">🚦</div>
            <div class="metric-label">Triage Simulator</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/04_triage_simulator.py", label="View →")

st.markdown("---")
st.caption("DentaML — Delta Dental Applied AI Portfolio Project")
