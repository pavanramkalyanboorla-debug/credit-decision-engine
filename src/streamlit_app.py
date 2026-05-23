# src/streamlit_app.py
"""Credit Decision Engine – Professional Dashboard."""

import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from src.inference_pipeline import InferencePipeline
from src.policies import (
    BinaryPolicy, TriagePolicy, optimize_policy, analytical_threshold,
)
from src.config import BusinessConfig, TriageConfig, ConstraintsConfig

# ═══════════════════════════════════════════════════
# Page config (must be first Streamlit command)
# ═══════════════════════════════════════════════════
st.set_page_config(
    page_title="Credit Decision Engine",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════
# Custom CSS – polished and professional
# ═══════════════════════════════════════════════════
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1F4E79;
        margin-top: 1.5rem;        /* ← prevents cropping under the Streamlit header */
        margin-bottom: 0.2rem;
        text-align: center;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4A4A4A;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #F8F9FA;
        border-radius: 12px;
        padding: 1.2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1F4E79;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #6c757d;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .decision-approve {
        color: #28a745;
        font-weight: 700;
        font-size: 1.4rem;
    }
    .decision-decline {
        color: #dc3545;
        font-weight: 700;
        font-size: 1.4rem;
    }
    .decision-review {
        color: #ffc107;
        font-weight: 700;
        font-size: 1.4rem;
    }
    .footer {
        text-align: center;
        color: #adb5bd;
        margin-top: 3rem;
        font-size: 0.8rem;
    }
    .stButton > button {
        background-color: #1F4E79;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        border: none;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        background-color: #2c6a9e;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════
# Cached resources
# ═══════════════════════════════════════════════════
@st.cache_resource
def load_pipeline():
    return InferencePipeline()

@st.cache_resource
def load_binary_policy():
    return BinaryPolicy()

pipeline = load_pipeline()
binary_policy = load_binary_policy()

# ═══════════════════════════════════════════════════
# Sidebar – Business Assumptions
# ═══════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Business Settings")
    st.markdown("---")
    profit = st.number_input("Profit per good loan ($)", value=1200, step=100, format="%d")
    lgd = st.number_input("Loss given default ($)", value=8000, step=500, format="%d")
    review_cost = st.number_input("Review cost ($)", value=150, step=10, format="%d")
    st.markdown("---")
    th = analytical_threshold(profit, lgd)
    st.metric("Break‑even Threshold", f"{th:.4f}")
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown(
        "This engine separates **probability estimation** from **business policy** "
        "to maximise risk‑adjusted portfolio value under operational constraints."
    )

# ═══════════════════════════════════════════════════
# Header
# ═══════════════════════════════════════════════════
st.markdown("<div class='main-header'>Credit Decision Engine</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub-header'>Calibrated PD · Binary & Triage Policy · Constrained Optimization</div>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ═══════════════════════════════════════════════════
# Tabs
# ═══════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(["📋 Single Applicant", "🔄 Triage Policy", "📊 Policy Optimizer"])

# ═══════════════════════════════════════════════════
# TAB 1: Single Applicant Prediction
# ═══════════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("### Applicant Information")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            util = st.number_input("Revolving Utilisation", 0.0, 10.0, 0.5, 0.01, key="util")
            age = st.number_input("Age", 18, 100, 40, key="age")
            income = st.number_input("Monthly Income ($)", 0.0, 100000.0, 5000.0, 100.0, key="income")
        with col_b:
            debt_ratio = st.number_input("Debt Ratio", 0.0, 100.0, 0.3, 0.01, key="dr")
            open_credit = st.number_input("Open Credit Lines", 0, 50, 5, key="ocl")
            real_estate = st.number_input("Real Estate Loans", 0, 20, 1, key="rel")
        with col_c:
            late30 = st.number_input("30‑59 Days Late", 0, 20, 0, key="l30")
            late60 = st.number_input("60‑89 Days Late", 0, 20, 0, key="l60")
            late90 = st.number_input("90+ Days Late", 0, 20, 0, key="l90")
            dependents = st.number_input("Dependents", 0.0, 20.0, 0.0, 1.0, key="dep")

        analyze_btn = st.button("🔍 Analyze Applicant", use_container_width=True)

    with col2:
        if analyze_btn:
            with st.spinner("Evaluating..."):
                applicant = {
                    "RevolvingUtilizationOfUnsecuredLines": util,
                    "age": int(age),
                    "NumberOfTime30-59DaysPastDueNotWorse": int(late30),
                    "DebtRatio": debt_ratio,
                    "MonthlyIncome": income if income > 0 else None,
                    "NumberOfOpenCreditLinesAndLoans": int(open_credit),
                    "NumberOfTimes90DaysLate": int(late90),
                    "NumberRealEstateLoansOrLines": int(real_estate),
                    "NumberOfTime60-89DaysPastDueNotWorse": int(late60),
                    "NumberOfDependents": dependents if dependents >= 0 else None,
                }
                df = pd.DataFrame([applicant])
                pd_val = float(pipeline.predict_proba(df)[0])
                decision = binary_policy.decide(pd_val)

            st.markdown("### 📊 Results")
            # Gauge
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=pd_val,
                    number={"font": {"size": 40, "color": "#1F4E79"}},
                    delta={"reference": th, "increasing": {"color": "red"}},
                    gauge={
                        "axis": {"range": [0, 0.5], "tickfont": {"size": 12}},
                        "bar": {"color": "#1F4E79"},
                        "steps": [
                            {"range": [0, th], "color": "rgba(40, 167, 69, 0.3)"},
                            {"range": [th, 0.5], "color": "rgba(220, 53, 69, 0.3)"},
                        ],
                        "threshold": {
                            "line": {"color": "red", "width": 3},
                            "thickness": 0.8,
                            "value": th,
                        },
                    },
                )
            )
            fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)

            # Decision card
            if decision == "approve":
                dec_class = "decision-approve"
                emv = (1 - pd_val) * profit - pd_val * lgd
            else:
                dec_class = "decision-decline"
                emv = 0.0

            st.markdown(f"<div class='metric-card'>"
                        f"<div class='metric-label'>Decision</div>"
                        f"<div class='{dec_class}'>{decision.upper()}</div>"
                        f"</div>", unsafe_allow_html=True)

            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.markdown(f"<div class='metric-card'>"
                            f"<div class='metric-label'>Prob. of Default</div>"
                            f"<div class='metric-value'>{pd_val:.4f}</div>"
                            f"</div>", unsafe_allow_html=True)
            with col_m2:
                st.markdown(f"<div class='metric-card'>"
                            f"<div class='metric-label'>Expected EMV</div>"
                            f"<div class='metric-value'>${emv:.2f}</div>"
                            f"</div>", unsafe_allow_html=True)
        else:
            st.info("Fill in the applicant details and click **Analyze** to see the decision.")

# ═══════════════════════════════════════════════════
# TAB 2: Triage Policy
# ═══════════════════════════════════════════════════
with tab2:
    st.markdown("### ⚙️ Triage Configuration")
    col1, col2 = st.columns(2)
    with col1:
        band_width = st.slider("Review Band Width", 0.01, 0.10, 0.04, 0.005)
        max_reviews = st.slider("Max Reviews per Period", 100, 5000, 1000, 100)
    with col2:
        base_intercept = st.slider("Base Intercept Rate", 0.1, 0.7, 0.3, 0.05)
        alpha_intercept = st.slider("PD Sensitivity (α)", 0.5, 5.0, 2.0, 0.1)
        false_decline = st.slider("False Decline Rate", 0.0, 0.2, 0.05, 0.01)

    triage = TriagePolicy(
        BusinessConfig(profit_per_loan=profit, loss_given_default=lgd, review_cost=review_cost),
        TriageConfig(band_width=band_width, max_reviews=max_reviews,
                     base_intercept=base_intercept, alpha_intercept=alpha_intercept,
                     false_decline_rate=false_decline),
    )

    st.markdown("---")
    st.markdown(f"**Auto‑Approve** < `{triage.threshold:.4f}`  |  "
                f"**Manual Review** < `{triage.threshold+band_width:.4f}`  |  "
                f"**Auto‑Decline** ≥ `{triage.threshold+band_width:.4f}`")

    if st.button("🔍 Test with Sample Applicant", key="triage_test"):
        with st.spinner("Simulating..."):
            applicant = {
                "RevolvingUtilizationOfUnsecuredLines": 0.85,
                "age": 35,
                "NumberOfTime30-59DaysPastDueNotWorse": 1,
                "DebtRatio": 0.4,
                "MonthlyIncome": 4000.0,
                "NumberOfOpenCreditLinesAndLoans": 6,
                "NumberOfTimes90DaysLate": 0,
                "NumberRealEstateLoansOrLines": 1,
                "NumberOfTime60-89DaysPastDueNotWorse": 0,
                "NumberOfDependents": 1.0,
            }
            df = pd.DataFrame([applicant])
            pd_val = float(pipeline.predict_proba(df)[0])
            decision = triage.decide(pd_val)

        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.markdown(f"<div class='metric-card'>"
                        f"<div class='metric-label'>Prob. of Default</div>"
                        f"<div class='metric-value'>{pd_val:.4f}</div>"
                        f"</div>", unsafe_allow_html=True)
        with col_m2:
            dec_class = ("decision-approve" if decision == "auto_approve"
                         else "decision-review" if decision == "manual_review"
                         else "decision-decline")
            st.markdown(f"<div class='metric-card'>"
                        f"<div class='metric-label'>Decision</div>"
                        f"<div class='{dec_class}'>{decision.replace('_', ' ').title()}</div>"
                        f"</div>", unsafe_allow_html=True)
        with col_m3:
            st.markdown(f"<div class='metric-card'>"
                        f"<div class='metric-label'>Band Width</div>"
                        f"<div class='metric-value'>{band_width:.4f}</div>"
                        f"</div>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════
# TAB 3: Policy Optimizer
# ═══════════════════════════════════════════════════
with tab3:
    st.markdown("### 🎯 Business Constraints")
    col1, col2, col3 = st.columns(3)
    with col1:
        max_def = st.slider("Max Default Rate", 0.04, 0.15, 0.08, 0.005)
    with col2:
        min_app = st.slider("Min Approval Rate", 0.3, 0.7, 0.45, 0.01)
    with col3:
        max_rev = st.slider("Max Review Rate", 0.02, 0.25, 0.10, 0.01)

    if st.button("🚀 Find Optimal Policy", use_container_width=True):
        with st.spinner("Searching policy space..."):
            try:
                demo_probs = joblib.load("artifacts/test_probs.pkl")
            except FileNotFoundError:
                st.error("Test probabilities not found. Please run the training pipeline first.")
                st.stop()

            constraints = ConstraintsConfig(
                max_default_rate=max_def,
                min_approval_rate=min_app,
                max_review_rate=max_rev,
            )
            best = optimize_policy(demo_probs, profit=profit, lgd=lgd, constraints=constraints)

        if best:
            th_best, bw, res = best
            st.success(f"✅ Best Policy: threshold = **{th_best:.4f}**, band width = **{bw:.4f}**")

            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.markdown(f"<div class='metric-card'>"
                            f"<div class='metric-label'>Expected EMV</div>"
                            f"<div class='metric-value'>${res['emv']:.2f}</div>"
                            f"</div>", unsafe_allow_html=True)
            with col_m2:
                st.markdown(f"<div class='metric-card'>"
                            f"<div class='metric-label'>Approval Rate</div>"
                            f"<div class='metric-value'>{(res['auto_approve_rate'] + res['review_rate']) * 100:.1f}%</div>"
                            f"</div>", unsafe_allow_html=True)
            with col_m3:
                st.markdown(f"<div class='metric-card'>"
                            f"<div class='metric-label'>Review Rate</div>"
                            f"<div class='metric-value'>{res['review_rate'] * 100:.1f}%</div>"
                            f"</div>", unsafe_allow_html=True)
        else:
            st.warning("No feasible policy found for these constraints. Try relaxing them.")

# ═══════════════════════════════════════════════════
# Footer
# ═══════════════════════════════════════════════════
st.markdown("---")
st.markdown("<div class='footer'>Credit Decision Engine v1.0 · Built with Streamlit & LightGBM</div>",
            unsafe_allow_html=True)