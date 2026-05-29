# src/streamlit_app.py
"""Credit Decision Engine – Production‑ready Dashboard."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px

from src.inference_pipeline import InferencePipeline
from src.policies import (
    BinaryPolicy, TriagePolicy, optimize_policy, analytical_threshold, expected_emv
)
from src.config import BusinessConfig, TriageConfig, ConstraintsConfig

# ═══════════════════ Services ═══════════════════
from src.services.explainability import ShapExplainer, plot_waterfall
from src.services.monitoring import psi, feature_drift
from src.services.confidence import DataQualityEstimator

# ═══════════════════ CSS ═══════════════════
def load_css(file_name: str) -> None:
    css_path = Path(__file__).parent / "ui" / file_name
    if css_path.exists():
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("styles.css")

st.set_page_config(page_title="Meridian · Credit Intelligence", page_icon="◈", layout="wide",
                   initial_sidebar_state="expanded")

# ═══════════════════ Cached resources ═══════════════════
@st.cache_resource
def load_pipeline(): return InferencePipeline()
@st.cache_resource
def load_binary_policy(): return BinaryPolicy()
@st.cache_resource
def load_metadata():
    try: return joblib.load("artifacts/model_metadata.pkl")
    except: return {}
@st.cache_resource
def load_calib_curve():
    try: from PIL import Image; return Image.open("artifacts/calibration_curve.png")
    except: return None
@st.cache_resource
def load_feature_engineer():
    try: return joblib.load("artifacts/feature_engineer.pkl")
    except: return None
@st.cache_resource
def load_base_model():
    try: return joblib.load("artifacts/base_model.pkl")
    except: return None
@st.cache_resource
def load_training_probs():
    try: return joblib.load("artifacts/test_probs.pkl")
    except: return None

pipeline         = load_pipeline()
binary_policy    = load_binary_policy()
metadata         = load_metadata()
calib_img        = load_calib_curve()
feature_engineer = load_feature_engineer()
base_model       = load_base_model()
training_probs   = load_training_probs()

# ── Data Quality estimator ──
@st.cache_resource
def load_quality_estimator():
    train_eng = np.load("artifacts/training_engineered_sample.npy")
    return DataQualityEstimator(train_eng)

quality_estimator = load_quality_estimator()

# ── SHAP explainer ──
@st.cache_resource
def load_shap_explainer():
    if feature_engineer is None or base_model is None: return None
    return ShapExplainer(base_model, feature_engineer)

shap_explainer = load_shap_explainer()

# ── Model/Policy versioning ──
MODEL_VERSION = metadata.get('calibration_method', 'uncalibrated') + " LightGBM"
POLICY_VERSION = "binary_v2 (analytical threshold)"

# ═══════════════════ Sidebar ═══════════════════
with st.sidebar:
    st.markdown("<div class='sb-wordmark'>◈ Meridian</div>", unsafe_allow_html=True)
    st.markdown("<div class='sb-tagline'>Credit Intelligence Engine</div>", unsafe_allow_html=True)
    st.markdown("<div class='sb-divider'></div>", unsafe_allow_html=True)
    st.markdown("<span class='sb-label'>Business Parameters</span>", unsafe_allow_html=True)
    profit      = st.number_input("Profit per good loan ($)", value=1200, step=100, format="%d")
    lgd         = st.number_input("Loss given default ($)",   value=8000, step=500, format="%d")
    review_cost = st.number_input("Review cost ($)",          value=150,  step=10,  format="%d")
    st.markdown("<div class='sb-divider'></div>", unsafe_allow_html=True)
    th = analytical_threshold(profit, lgd)
    st.metric("Break‑even Threshold", f"{th:.4f}")
    st.markdown("<div class='sb-divider'></div>", unsafe_allow_html=True)
    st.markdown("<div class='sb-info'>Meridian decouples <strong>probability estimation</strong> from "
                "<strong>business policy</strong>, maximising risk‑adjusted portfolio value under "
                "operational constraints.</div>", unsafe_allow_html=True)
    st.markdown("<div class='sb-divider'></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='sb-version'>Model: {MODEL_VERSION}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='sb-version' style='margin-top:0.3rem;'>Policy: {POLICY_VERSION}</div>", unsafe_allow_html=True)

# ═══════════════════ Masthead ═══════════════════
st.markdown("<div class='masthead-title'>Credit Decision Engine</div>", unsafe_allow_html=True)
st.markdown("<div class='masthead-sub'>"
            "Calibrated PD Estimation <span>·</span> Binary &amp; Triage Policy <span>·</span> Constrained Optimisation"
            "</div>", unsafe_allow_html=True)

# ═══════════════════ Tabs ═══════════════════
t1, t2, t3, t4, t5, t6 = st.tabs([
    "Applicant Analysis", "Triage Policy", "Policy Optimiser",
    "Diagnostics", "Stress Test", "Learn"
])

# ═══════════════════ TAB 1: Applicant Analysis ═══════════════════
with t1:
    st.markdown("<div class='section-header'>Single Applicant</div>", unsafe_allow_html=True)
    col_form, col_res = st.columns([1.15, 1], gap="large")

    with col_form:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("<div class='col-header'>Credit Behaviour</div>", unsafe_allow_html=True)
            util   = st.number_input("Revolving Utilisation", 0.0, 10.0, 0.5, 0.01, key="util")
            late30 = st.number_input("30–59 Days Late",       0, 20, 0,           key="l30")
            late60 = st.number_input("60–89 Days Late",       0, 20, 0,           key="l60")
            late90 = st.number_input("90+ Days Late",         0, 20, 0,           key="l90")
        with c2:
            st.markdown("<div class='col-header'>Demographics</div>", unsafe_allow_html=True)
            age        = st.number_input("Age",               18, 100, 40,          key="age")
            income     = st.number_input("Monthly Income ($)", 0.0, 100_000.0, 5000.0, 100.0, key="income")
            dependents = st.number_input("Dependents",        0.0, 20.0, 0.0, 1.0, key="dep")
        with c3:
            st.markdown("<div class='col-header'>Liabilities</div>", unsafe_allow_html=True)
            debt_ratio  = st.number_input("Debt Ratio",        0.0, 100.0, 0.3, 0.01, key="dr")
            open_credit = st.number_input("Open Credit Lines", 0, 50, 5,              key="ocl")
            real_estate = st.number_input("Real Estate Loans", 0, 20, 1,              key="rel")
        st.markdown("<br>", unsafe_allow_html=True)
        analyze_btn = st.button("◈  Analyse Applicant", use_container_width=True)

    with col_res:
        if analyze_btn:
            with st.spinner("Evaluating applicant..."):
                applicant = {
                    "RevolvingUtilizationOfUnsecuredLines":  util,
                    "age":                                   int(age),
                    "NumberOfTime30-59DaysPastDueNotWorse":  int(late30),
                    "DebtRatio":                             debt_ratio,
                    "MonthlyIncome":                         income if income > 0 else None,
                    "NumberOfOpenCreditLinesAndLoans":        int(open_credit),
                    "NumberOfTimes90DaysLate":               int(late90),
                    "NumberRealEstateLoansOrLines":          int(real_estate),
                    "NumberOfTime60-89DaysPastDueNotWorse":  int(late60),
                    "NumberOfDependents":                    dependents if dependents >= 0 else None,
                }
                raw_df   = pd.DataFrame([applicant])
                pd_val   = float(pipeline.predict_proba(raw_df)[0])
                decision = binary_policy.decide(pd_val)

                # Data Quality
                X_eng = feature_engineer.transform(raw_df)
                quality = quality_estimator.assess(X_eng.values[0]) if feature_engineer else "N/A"

            st.markdown("<div class='result-panel-header'>Risk Assessment</div>", unsafe_allow_html=True)
            gauge_color = "#34D399" if decision == "approve" else "#F87171"
            fig = go.Figure(go.Indicator(mode="gauge+number", value=pd_val,
                                         number={"font": {"size": 36, "color": "#C9A96E", "family": "DM Mono"}, "valueformat": ".4f"},
                                         gauge={
                                             "axis": {"range": [0, 0.5], "tickfont": {"size": 10, "color": "#6B7694"}},
                                             "bar": {"color": gauge_color, "thickness": 0.6},
                                             "bgcolor": "#161B26", "borderwidth": 0,
                                             "steps": [{"range": [0, th], "color": "rgba(52,211,153,0.12)"},
                                                       {"range": [th, 0.5], "color": "rgba(248,113,113,0.12)"}],
                                             "threshold": {"line": {"color": "#C9A96E", "width": 2}, "thickness": 0.75, "value": th}
                                         }))
            fig.update_layout(height=215, margin=dict(l=20, r=20, t=35, b=5),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width='stretch')

            if decision == "approve":
                badge_cls, badge_txt = "badge badge-approve", "● Approved"
                emv = (1 - pd_val) * profit - pd_val * lgd
            else:
                badge_cls, badge_txt = "badge badge-decline", "● Declined"
                emv = 0.0
            st.markdown(f"<div style='text-align:center; margin: 0.5rem 0 1.25rem;'><span class='{badge_cls}'>{badge_txt}</span></div>", unsafe_allow_html=True)

            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(f"<div class='metric-card'><div class='metric-label'>Prob. of Default</div><div class='metric-value mono'>{pd_val:.4f}</div><div class='metric-sub'>Break‑even at {th:.4f}</div></div>", unsafe_allow_html=True)
            with m2:
                emv_fmt = f"${emv:,.0f}" if emv >= 0 else f"−${abs(emv):,.0f}"
                st.markdown(f"<div class='metric-card'><div class='metric-label'>Expected Net Value</div><div class='metric-value'>{emv_fmt}</div><div class='metric-sub'>Risk‑adjusted EMV</div></div>", unsafe_allow_html=True)
            with m3:
                q_color = {"Good": "#34D399", "Fair": "#FBB040", "Poor": "#F87171"}.get(quality, "#6B7694")
                st.markdown(f"<div class='metric-card'><div class='metric-label'>Data Quality</div><div class='metric-value' style='color:{q_color}; font-size:1.3rem;'>{quality}</div><div class='metric-sub'>Based on distance to training data</div></div>", unsafe_allow_html=True)
        else:
            st.markdown("""<div class='result-panel'><div class='result-panel-header'>Risk Assessment</div>
                        <div class='empty-state'><div class='empty-state-icon'>◈</div>
                        <div class='empty-state-title'>Awaiting Input</div>
                        <div class='empty-state-body'>Complete the applicant profile<br>and click <strong>Analyse</strong> to view the decision.</div></div></div>""", unsafe_allow_html=True)

    # ── SHAP explanation – simple dark‑themed horizontal bar chart ──
    if analyze_btn and shap_explainer is not None:
        st.markdown("<div class='section-header' style='margin-top:2rem;'>Why this decision?</div>", unsafe_allow_html=True)
        st.markdown(
            "**How to read this chart:** Each bar shows how a feature pushed the default probability "
            "**up** (red) or **down** (blue). The longer the bar, the stronger the effect. "
            "Only the top 5 features are shown."
        )
        with st.spinner("Computing SHAP..."):
            exp = shap_explainer.explain(raw_df)
            vals = exp.values
            features = exp.feature_names
            # Keep top 5 by absolute value
            indices = np.argsort(np.abs(vals))[-5:]
            indices = indices[::-1]
            vals_plot = vals[indices]
            names_plot = [features[i] for i in indices]
            colors = ['#F87171' if v > 0 else '#60A5FA' for v in vals_plot]

            fig_explain = go.Figure(go.Bar(
                x=vals_plot,
                y=names_plot,
                orientation='h',
                marker_color=colors,
                text=[f"{v:+.4f}" for v in vals_plot],
                textposition='outside'
            ))
            fig_explain.update_layout(
                template="plotly_dark",
                height=250,
                margin=dict(l=20, r=20, t=20, b=5),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#C8CDD8"),
                xaxis_title="SHAP value (probability points)",
                yaxis_title="",
            )
            st.plotly_chart(fig_explain, width='stretch')

    # Batch Decisioning
    st.markdown("---")
    st.markdown("<div class='section-header'>Batch Decisioning</div>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload a CSV with applicant data", type="csv")
    if uploaded_file:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"Loaded {len(batch_df)} applicants.")
            with st.spinner("Scoring portfolio..."):
                if "SeriousDlqin2yrs" in batch_df.columns:
                    batch_df = batch_df.drop(columns=["SeriousDlqin2yrs"])
                batch_pd = pipeline.predict_proba(batch_df)
                batch_df["PD_Default"] = batch_pd
                batch_df["Decision"] = batch_df["PD_Default"].apply(binary_policy.decide)
                st.session_state.batch_df = batch_df
                st.dataframe(batch_df.head())
                csv = batch_df.to_csv(index=False).encode('utf-8')
                st.download_button("Download Portfolio Decisions", csv, "portfolio_decisions.csv", "text/csv")
        except Exception as e:
            st.error(f"Error: {e}")

# ═══════════════════ TAB 2: Triage Policy ═══════════════════
with t2:
    st.markdown("<div class='section-header'>Triage Configuration</div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2, gap="large")
    with col1:
        band_width      = st.slider("Review Band Width",       0.01, 0.10, 0.04, 0.005)
        max_reviews     = st.slider("Max Reviews per Period",  100,  5000, 1000, 100)
        base_intercept  = st.slider("Base Intercept Rate",     0.1,  0.7,  0.3,  0.05)
    with col2:
        alpha_intercept = st.slider("PD Sensitivity (α)",      0.5,  5.0,  2.0,  0.1)
        false_decline   = st.slider("False Decline Rate",      0.0,  0.2,  0.05, 0.01)

    triage = TriagePolicy(
        BusinessConfig(profit_per_loan=profit, loss_given_default=lgd, review_cost=review_cost),
        TriageConfig(band_width=band_width, max_reviews=max_reviews,
                     base_intercept=base_intercept, alpha_intercept=alpha_intercept,
                     false_decline_rate=false_decline),
    )
    st.markdown(f"<div class='threshold-banner'>"
                f"<div class='tb-item'><div class='tb-dot' style='background:#34D399'></div><span class='tb-label'>Auto‑Approve</span><span class='tb-val'>&lt;&nbsp;{triage.threshold:.4f}</span></div>"
                f"<div class='tb-item'><div class='tb-dot' style='background:#FBB040'></div><span class='tb-label'>Review Band</span><span class='tb-val'>{triage.threshold:.4f} – {triage.threshold + band_width:.4f}</span></div>"
                f"<div class='tb-item'><div class='tb-dot' style='background:#F87171'></div><span class='tb-label'>Auto‑Decline</span><span class='tb-val'>≥&nbsp;{triage.threshold + band_width:.4f}</span></div>"
                f"</div>", unsafe_allow_html=True)

    if st.button("◈  Test with Sample Applicant", key="triage_test"):
        with st.spinner("Simulating..."):
            sample = {"RevolvingUtilizationOfUnsecuredLines": 0.85, "age": 35, "NumberOfTime30-59DaysPastDueNotWorse": 1,
                      "DebtRatio": 0.4, "MonthlyIncome": 4000.0, "NumberOfOpenCreditLinesAndLoans": 6,
                      "NumberOfTimes90DaysLate": 0, "NumberRealEstateLoansOrLines": 1,
                      "NumberOfTime60-89DaysPastDueNotWorse": 0, "NumberOfDependents": 1.0}
            pd_val = float(pipeline.predict_proba(pd.DataFrame([sample]))[0])
            decision = triage.decide(pd_val)
        m1, m2, m3 = st.columns(3)
        with m1: st.markdown(f"<div class='metric-card'><div class='metric-label'>Prob. of Default</div><div class='metric-value mono'>{pd_val:.4f}</div></div>", unsafe_allow_html=True)
        with m2:
            bc, bt = ("badge badge-approve", "● Auto Approved") if decision == "auto_approve" else (
                ("badge badge-review", "● Manual Review") if decision == "manual_review" else ("badge badge-decline", "● Auto Declined"))
            st.markdown(f"<div class='metric-card'><div class='metric-label'>Triage Decision</div><div style='margin-top:0.6rem'><span class='{bc}'>{bt}</span></div></div>", unsafe_allow_html=True)
        with m3: st.markdown(f"<div class='metric-card'><div class='metric-label'>Review Band Width</div><div class='metric-value mono'>{band_width:.4f}</div></div>", unsafe_allow_html=True)

# ═══════════════════ TAB 3: Policy Optimiser ═══════════════════
with t3:
    st.markdown("<div class='section-header'>Business Constraints</div>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        max_def = st.slider("Max Default Rate",  0.04, 0.15, 0.08, 0.005)
    with col2:
        min_app = st.slider("Min Approval Rate", 0.30, 0.70, 0.45, 0.010)
    with col3:
        max_rev = st.slider("Max Review Rate",   0.02, 0.25, 0.10, 0.010)

    st.markdown("<br>", unsafe_allow_html=True)
    optimise_btn = st.button("◈  Find Optimal Policy", use_container_width=True)

    if optimise_btn:
        with st.spinner("Searching policy space..."):
            try:
                demo_probs = joblib.load("artifacts/test_probs.pkl")
            except FileNotFoundError:
                st.error("Test probabilities not found. Run the training pipeline first.")
                st.stop()

            constraints = ConstraintsConfig(
                max_default_rate=max_def,
                min_approval_rate=min_app,
                max_review_rate=max_rev,
            )
            best = optimize_policy(demo_probs, profit=profit, lgd=lgd, constraints=constraints)

        if best:
            th_best, bw, res = best
            st.success(f"Optimal policy found — Threshold: **{th_best:.4f}**  |  Band Width: **{bw:.4f}**")
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(
                    f"<div class='metric-card'>"
                    f"<div class='metric-label'>Expected EMV</div>"
                    f"<div class='metric-value'>${res['emv']:,.0f}</div>"
                    f"</div>", unsafe_allow_html=True,
                )
            with m2:
                approval_rate = (res['auto_approve_rate'] + res['review_rate']) * 100
                st.markdown(
                    f"<div class='metric-card'>"
                    f"<div class='metric-label'>Approval Rate</div>"
                    f"<div class='metric-value'>{approval_rate:.1f}%</div>"
                    f"</div>", unsafe_allow_html=True,
                )
            with m3:
                st.markdown(
                    f"<div class='metric-card'>"
                    f"<div class='metric-label'>Review Rate</div>"
                    f"<div class='metric-value'>{res['review_rate'] * 100:.1f}%</div>"
                    f"</div>", unsafe_allow_html=True,
                )

            # EMV sensitivity across thresholds
            st.markdown("#### 📈 EMV Sensitivity Across Thresholds")
            sweep_thresh = np.linspace(0.01, 0.5, 100)
            emv_sweep = []
            for t in sweep_thresh:
                tmp_policy = TriagePolicy(
                    BusinessConfig(profit_per_loan=profit, loss_given_default=lgd, review_cost=review_cost),
                    TriageConfig(band_width=bw, max_reviews=1000, base_intercept=0.3, alpha_intercept=2.0, false_decline_rate=0.05),
                )
                tmp_policy.threshold = t
                ev = tmp_policy.evaluate(demo_probs)
                emv_sweep.append(ev['emv'])

            fig_sens = go.Figure()
            fig_sens.add_trace(go.Scatter(x=sweep_thresh, y=emv_sweep, mode='lines', name='EMV', line=dict(color='#C9A96E')))
            fig_sens.add_vline(x=th_best, line_dash='dash', line_color='#34D399', annotation_text='Optimal')
            fig_sens.update_layout(
                template="plotly_dark",
                height=250,
                margin=dict(l=20, r=20, t=30, b=5),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_sens, width='stretch')
        else:
            st.warning("No feasible policy found. Try relaxing the constraints.")

# ═══════════════════ TAB 4: Diagnostics ═══════════════════
with t4:
    st.markdown("<div class='section-header'>Model Diagnostics</div>", unsafe_allow_html=True)
    if metadata:
        st.markdown("#### Performance Metrics")
        cols = st.columns(4)
        with cols[0]:
            st.metric("ROC‑AUC", f"{metadata.get('roc_auc', 0):.3f}")
        with cols[1]:
            st.metric("PR‑AUC", f"{metadata.get('pr_auc', 0):.3f}")
        with cols[2]:
            st.metric("Brier Score", f"{metadata.get('brier', 0):.4f}")
        with cols[3]:
            st.metric("Calibration", metadata.get('calibration_method', 'none').title())

    if calib_img is not None:
        st.markdown("#### Calibration Reliability Diagram")
        st.image(calib_img, width=600)
    else:
        st.info("Calibration curve image not found. Generate it by running the training pipeline.")

    st.markdown("#### Global Feature Importance (Gain)")
    try:
        base_model = joblib.load("artifacts/base_model.pkl")
        importance_df = pd.DataFrame({
            'feature': base_model.feature_name_,
            'gain': base_model.booster_.feature_importance(importance_type='gain')
        }).sort_values('gain', ascending=False).head(10)
        fig_imp = px.bar(importance_df, x='gain', y='feature', orientation='h',
                         title='Feature Importance (Gain)',
                         labels={'gain':'Gain', 'feature':'Feature'},
                         color_discrete_sequence=['#C9A96E'])
        fig_imp.update_layout(
            template="plotly_dark",
            height=350,
            margin=dict(l=20, r=20, t=40, b=5),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_imp, width='stretch')
    except Exception as e:
        st.warning("Could not load feature importance. Ensure base_model.pkl exists.")

    # ── PD Drift ──
    st.markdown("#### Population Stability: PD Distribution")
    if training_probs is not None:
        if "batch_df" in st.session_state and st.session_state.batch_df is not None:
            batch_probs = st.session_state.batch_df['PD_Default']
            psi_val = psi(training_probs, batch_probs)
            st.metric("PSI", f"{psi_val:.4f}")
            fig, ax = plt.subplots()
            ax.hist(training_probs, bins=50, alpha=0.6, label='Training')
            ax.hist(batch_probs, bins=50, alpha=0.6, label='Current Batch')
            ax.legend()
            st.pyplot(fig, use_container_width=True)
        else:
            st.info("Upload a batch in Applicant Analysis to compute drift.")
    else:
        st.info("Training probabilities not available.")

# ═══════════════════ TAB 5: Stress Test ═══════════════════
with t5:
    st.markdown("<div class='section-header'>Portfolio Stress Test</div>", unsafe_allow_html=True)
    stress = st.slider("PD multiplier (e.g., 1.5 = +50%)", 0.5, 3.0, 1.0, 0.1)
    if training_probs is not None:
        stressed = np.clip(training_probs * stress, 0, 1)
        emv_st, app_st, _ = expected_emv(stressed, th)
        col_s1, col_s2 = st.columns(2)
        col_s1.metric("Stressed EMV", f"${emv_st:,.0f}")
        col_s2.metric("Approval Rate", f"{app_st*100:.1f}%")
    else:
        st.info("Training probabilities not available.")

# ═══════════════════ TAB 6: Learn (full content) ═══════════════════
with t6:
    st.markdown("<div class='section-header'>Understanding the Credit Decision Engine</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='learn-intro'>"
        "This engine separates two concerns that are often conflated: <strong>estimating risk</strong> "
        "(what is the probability this borrower defaults?) and <strong>making a decision</strong> "
        "(given that risk, what is the optimal business action?). "
        "The expanders below explain each concept in plain language, with concrete examples."
        "</div>",
        unsafe_allow_html=True,
    )

    with st.expander("⬡  How to Use This Dashboard", expanded=True):
        st.markdown("""
        <div class='steps-list'>
          <div class='step-row'>
            <div class='step-num'>1</div>
            <div class='step-body'>
              <div class='step-title'>Set Your Business Numbers (Sidebar)</div>
              <div class='step-desc'>
                Use the sidebar to tell the engine how much you <strong>earn</strong> from a good loan and how much you <strong>lose</strong> when a borrower defaults.<br><br>
                <em>Example:</em> If you set <strong>Profit per good loan = $1,200</strong> and <strong>Loss Given Default = $8,000</strong>, the break‑even threshold becomes <strong>0.1304</strong> (around 13%).<br>
                That means any applicant with a predicted default probability above 13% is expected to lose money, so the engine will recommend <strong>Decline</strong>.
              </div>
            </div>
          </div>
          <div class='step-row'>
            <div class='step-num'>2</div>
            <div class='step-body'>
              <div class='step-title'>Analyse a Single Applicant (Applicant Analysis Tab)</div>
              <div class='step-desc'>
                Go to the <strong>Applicant Analysis</strong> tab. Fill in the applicant's details—credit behaviour, demographics, and liabilities. Then click <strong>Analyse Applicant</strong>.<br><br>
                You'll see a gauge that shows the applicant's default probability and whether it falls in the green (profitable) or red (unprofitable) zone. Below the gauge, you'll get the decision (Approved or Declined), the expected net value, and a Data Quality indicator.<br><br>
                <em>Try this example:</em> Keep the default business numbers. Enter <strong>Revolving Utilisation = 0.5</strong>, <strong>Age = 40</strong>, <strong>Monthly Income = 5000</strong>, <strong>Debt Ratio = 0.3</strong>, <strong>Open Credit Lines = 5</strong>, <strong>Real Estate Loans = 1</strong>, all delinquency fields = 0, and <strong>Dependents = 0</strong>. Click Analyse. The result should be Approved with a low PD.
              </div>
            </div>
          </div>
          <div class='step-row'>
            <div class='step-num'>3</div>
            <div class='step-body'>
              <div class='step-title'>Understand “Why” (Feature Contributions)</div>
              <div class='step-desc'>
                After analysing an applicant, scroll down to see a chart called <strong>Why this decision?</strong>. Red bars pushed the risk higher; blue bars pushed it lower. The longer the bar, the bigger the impact.<br><br>
                <em>Example:</em> If the chart shows a large red bar for “Revolving Utilisation”, it means the applicant is using a lot of their available credit, which increases their default risk. A blue bar for “Monthly Income” means a higher income reduces the risk.
              </div>
            </div>
          </div>
          <div class='step-row'>
            <div class='step-num'>4</div>
            <div class='step-body'>
              <div class='step-title'>Process Many Applicants at Once (Batch Decisioning)</div>
              <div class='step-desc'>
                At the bottom of the Applicant Analysis tab, you can upload a CSV file with multiple applicants. The engine will score all of them and let you download a file with their default probabilities and decisions. Use the same columns as the single‑applicant form.
              </div>
            </div>
          </div>
          <div class='step-row'>
            <div class='step-num'>5</div>
            <div class='step-body'>
              <div class='step-title'>Simulate a Human Review Queue (Triage Policy Tab)</div>
              <div class='step-desc'>
                The <strong>Triage Policy</strong> tab lets you add a “grey zone” where borderline applicants are sent to a human underwriter instead of being auto‑approved or auto‑declined. Adjust the <strong>Review Band Width</strong> (how wide the grey zone is) and <strong>Max Reviews per Period</strong> (how many humans can handle).<br><br>
                <em>Example:</em> With the default threshold of 0.13 and a band width of 0.04, applicants with PD between 0.13 and 0.17 will go to manual review. Click <strong>Test with Sample Applicant</strong> to see how a typical case is routed.
              </div>
            </div>
          </div>
          <div class='step-row'>
            <div class='step-num'>6</div>
            <div class='step-body'>
              <div class='step-title'>Find the Best Policy Automatically (Policy Optimiser Tab)</div>
              <div class='step-desc'>
                In the <strong>Policy Optimiser</strong> tab, you can set hard limits: maximum default rate you can tolerate, minimum approval rate to keep the business running, and maximum review rate (staff capacity). Click <strong>Find Optimal Policy</strong> and the engine searches hundreds of combinations to find the best threshold and band width that maximise profit while respecting your limits.<br><br>
                <em>Example:</em> Set Max Default Rate = 8%, Min Approval Rate = 45%, Max Review Rate = 10%. The optimiser might suggest a threshold of 0.14 and a band width of 0.03.
              </div>
            </div>
          </div>
          <div class='step-row'>
            <div class='step-num'>7</div>
            <div class='step-body'>
              <div class='step-title'>Check the Engine's Health (Diagnostics Tab)</div>
              <div class='step-desc'>
                The Diagnostics tab shows how accurate the model is (ROC‑AUC, Brier Score), whether its probabilities are reliable (calibration curve), and which features are most important. After uploading a batch in Applicant Analysis, you can also see if the new applicants look different from the ones the model was trained on (PSI drift).
              </div>
            </div>
          </div>
          <div class='step-row'>
            <div class='step-num'>8</div>
            <div class='step-body'>
              <div class='step-title'>Test Worst‑Case Scenarios (Stress Test Tab)</div>
              <div class='step-desc'>
                The Stress Test tab lets you ask “what if things get worse?”. Move the slider to multiply all default probabilities by a factor (e.g., 1.5 = +50%). The dashboard shows how much the expected profit would drop and how many fewer applicants would be approved.<br><br>
                <em>Example:</em> Set the multiplier to 2.0 (simulating a severe recession). The Stressed EMV might go negative, and the approval rate could fall sharply—showing that the current policy would need to be tightened.
              </div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with st.expander("⬡  Key Terminology", expanded=False):
        st.markdown("""
        <div class='gloss-grid'>
          <div class='gloss-card'>
            <div class='gloss-term'>PD — Probability of Default</div>
            <div class='gloss-def'>
              The estimated chance that a borrower will fail to repay within two years. <br>
              A PD of <strong>0.10</strong> means: “Out of 100 similar applicants, we expect about 10 to default.” <br>
              The model is <strong>calibrated</strong>, so a PD of 10% should actually happen 10% of the time—not just a ranking score.
            </div>
          </div>
          <div class='gloss-card'>
            <div class='gloss-term'>LGD — Loss Given Default</div>
            <div class='gloss-def'>
              The dollar amount lost if a borrower defaults (e.g., $8,000). This is a <em>business assumption</em>, not a prediction. You set it in the sidebar.<br>
              <em>Example:</em> If the bank typically recovers 20% of a defaulted loan, and the average loan size is $10,000, the LGD might be $8,000.
            </div>
          </div>
          <div class='gloss-card'>
            <div class='gloss-term'>EMV — Expected Monetary Value</div>
            <div class='gloss-def'>
              Average profit or loss per loan after accounting for default risk and payoff asymmetry.<br>
              <em>Calculation:</em> <span class='gloss-formula'>EMV = (1 − PD) × Profit − PD × LGD</span><br>
              <em>Example:</em> If PD = 0.10, Profit = $1,200, LGD = $8,000 → EMV = (0.90 × 1200) − (0.10 × 8000) = $1,080 − $800 = <strong>$280 expected profit</strong>.
            </div>
          </div>
          <div class='gloss-card'>
            <div class='gloss-term'>Analytical Threshold</div>
            <div class='gloss-def'>
              The break‑even PD above which a loan is expected to lose money.<br>
              <em>Formula:</em> <span class='gloss-formula'>threshold = Profit / (Profit + LGD)</span><br>
              Derived entirely from your business inputs—no data required.<br>
              <em>Example:</em> Profit $1,200, LGD $8,000 → threshold = 1200 / (1200+8000) = <strong>0.1304</strong>.
            </div>
          </div>
          <div class='gloss-card'>
            <div class='gloss-term'>Triage Policy</div>
            <div class='gloss-def'>
              A three‑way rule: <strong>auto‑approve</strong> low‑risk, <strong>manual review</strong> borderline, <strong>auto‑decline</strong> high‑risk. The review band sits just above the threshold because those are the riskiest cases worth a second look. The engine also respects a capacity limit—only the riskiest borderline applicants are reviewed.
            </div>
          </div>
          <div class='gloss-card'>
            <div class='gloss-term'>Intercept Rate</div>
            <div class='gloss-def'>
              The fraction of true defaults that a human reviewer catches. Modelled as increasing with PD: <code>intercept = base + α × PD</code>.<br>
              <em>Example:</em> Base = 0.3, α = 2.0, PD = 0.12 → intercept = 0.3 + 2×0.12 = 0.54 → reviewer catches 54% of defaults in this risk range.
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with st.expander("⬡  How It Works", expanded=False):
        st.markdown("""
        <div class='steps-list'>
          <div class='step-row'>
            <div class='step-num'>1</div>
            <div class='step-body'>
              <div class='step-title'>Feature Engineering</div>
              <div class='step-desc'>Raw applicant data passes through a single <code>sklearn</code> transformer
              that caps extreme outliers, creates binary distress flags (e.g. late payment indicators),
              and log-transforms monthly income to reduce skew.</div>
            </div>
          </div>
          <div class='step-row'>
            <div class='step-num'>2</div>
            <div class='step-body'>
              <div class='step-title'>Risk Scoring</div>
              <div class='step-desc'>A trained LightGBM model produces a raw default probability.
              This is then <strong>calibrated</strong> (Platt scaling or isotonic regression) to ensure
              the scores are reliable estimates of true frequency — not just rank orderings.</div>
            </div>
          </div>
          <div class='step-row'>
            <div class='step-num'>3</div>
            <div class='step-body'>
              <div class='step-title'>Policy Decision</div>
              <div class='step-desc'>The calibrated PD is compared against the analytical threshold
              for a binary Approve/Decline, or against the triage band edges
              for a three-way Auto-Approve / Manual Review / Auto-Decline decision.</div>
            </div>
          </div>
          <div class='step-row'>
            <div class='step-num'>4</div>
            <div class='step-body'>
              <div class='step-title'>Portfolio Optimisation</div>
              <div class='step-desc'>When evaluating many applicants, the system sweeps the
              threshold and band-width space, respects business constraints
              (max default rate, min approval rate, review capacity), and returns the
              policy configuration that maximises expected portfolio EMV.</div>
            </div>
          </div>
          <div class='step-row'>
            <div class='step-num'>5</div>
            <div class='step-body'>
              <div class='step-title'>Monitoring & Diagnostics</div>
              <div class='step-desc'>After deployment, the system tracks PSI (Population Stability Index)
              to detect PD drift, monitors calibration stability, and compares feature distributions
              to the training baseline. This alerts operators to potential degradation before it impacts decisions.</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with st.expander("⬡  Use Cases", expanded=False):
        st.markdown("""
        <div class='usecase-grid'>
          <div class='usecase-card'>
            <div class='usecase-icon'>🏦</div>
            <div class='usecase-title'>Loan Officer Dashboard</div>
            <div class='usecase-desc'>Instantly approve or escalate a single application.
            The calibrated PD, Data Quality indicator, and SHAP explanations give the officer
            full visibility into the risk-adjusted value and reliability of every decision.</div>
          </div>
          <div class='usecase-card'>
            <div class='usecase-icon'>📐</div>
            <div class='usecase-title'>Credit Policy Simulation</div>
            <div class='usecase-desc'>A risk manager adjusts profit, LGD and review capacity
            assumptions in the sidebar to see how the optimal threshold shifts —
            before rolling any changes out to production.</div>
          </div>
          <div class='usecase-card'>
            <div class='usecase-icon'>📉</div>
            <div class='usecase-title'>Portfolio Stress Testing</div>
            <div class='usecase-desc'>Apply macroeconomic shocks — e.g. raise LGD or multiply all PDs by 1.5 —
            and observe how stressed EMV and approval rates change. This tab turns a single number into
            a what‑if planning tool.</div>
          </div>
          <div class='usecase-card'>
            <div class='usecase-icon'>⚖️</div>
            <div class='usecase-title'>Audit &amp; Compliance</div>
            <div class='usecase-desc'>Demonstrate that every decision follows consistent,
            calibrated probabilities and clearly defined business rules — not black-box
            heuristics — making the process fully auditable and explainable.</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with st.expander("⬡  Interpreting the Dashboard", expanded=False):
        st.markdown("""
        <div class='guide-row'>
          <div class='guide-icon-wrap'>⏲</div>
          <div class='guide-body'>
            <div class='guide-title'>Gauge Chart</div>
            <div class='guide-desc'>Shows the applicant's PD relative to the break-even threshold (gold line).
            The green zone to the left of the threshold is the profitable region; the red zone to the right
            is where expected value turns negative. The closer to zero, the stronger the application.</div>
          </div>
        </div>
        <div class='guide-row'>
          <div class='guide-icon-wrap'>🏷</div>
          <div class='guide-body'>
            <div class='guide-title'>Decision Badge</div>
            <div class='guide-desc'>Colour-coded outcome: <strong style="color:#34D399">Approved</strong>
            (PD below threshold), <strong style="color:#FBB040">Manual Review</strong>
            (PD inside triage band), or <strong style="color:#F87171">Declined</strong>
            (PD above band). The expected monetary value below the badge shows the
            risk-adjusted profit if the loan is approved.</div>
          </div>
        </div>
        <div class='guide-row'>
          <div class='guide-icon-wrap'>🔍</div>
          <div class='guide-body'>
            <div class='guide-title'>Feature Contributions</div>
            <div class='guide-desc'>Shows the top features that pushed the PD up or down for the current applicant.
            Red bars increase risk, blue bars decrease it. This makes the model's reasoning transparent
            and actionable.</div>
          </div>
        </div>
        <div class='guide-row'>
          <div class='guide-icon-wrap'>🛡️</div>
          <div class='guide-body'>
            <div class='guide-title'>Data Quality Indicator</div>
            <div class='guide-desc'>Evaluates how typical the applicant's features are compared to the training data.
            'Good' means the model's prediction is well-supported; 'Poor' signals that the applicant is far from
            what the model has seen, and the prediction should be treated with caution.</div>
          </div>
        </div>
        <div class='guide-row'>
          <div class='guide-icon-wrap'>🎯</div>
          <div class='guide-body'>
            <div class='guide-title'>Policy Optimiser</div>
            <div class='guide-desc'>A "what-if" sandbox. Set your business constraints — maximum default rate,
            minimum approval rate, review queue capacity — and the engine sweeps hundreds of
            threshold/band combinations to find the one that maximises portfolio EMV
            without violating any constraint.</div>
          </div>
        </div>
        <div class='guide-row'>
          <div class='guide-icon-wrap'>📊</div>
          <div class='guide-body'>
            <div class='guide-title'>Diagnostics Tab</div>
            <div class='guide-desc'>Holds the model's performance metrics (ROC-AUC, PR-AUC, Brier Score),
            calibration curve, global feature importance, and PSI drift monitoring when a batch is uploaded.
            This is the health dashboard for the entire decision engine.</div>
          </div>
        </div>
        <div class='guide-row'>
          <div class='guide-icon-wrap'>⚡</div>
          <div class='guide-body'>
            <div class='guide-title'>Stress Test Tab</div>
            <div class='guide-desc'>Multiplies all PDs by a factor to simulate a sudden increase in default risk.
            Observe how the portfolio EMV and approval rate would change under adverse conditions —
            a quick, powerful tool for risk appetite discussions.</div>
          </div>
        </div>
        <div class='guide-row'>
          <div class='guide-icon-wrap'>⚙️</div>
          <div class='guide-body'>
            <div class='guide-title'>Sidebar Parameters</div>
            <div class='guide-desc'>Profit per good loan and Loss Given Default are the two levers that
            shift the break-even threshold. Increasing profit lowers the threshold (approve more),
            increasing LGD raises it (approve less). Review cost affects only the triage policy's
            EMV calculation — it does not change the threshold.</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

# ═══════════════════ Footer ═══════════════════
st.markdown("""
<div class='footer'>
  <div class='footer-inner'>
    <span>◈ MERIDIAN</span>
    <span class='footer-dot'>·</span>
    <span>v1.0 · PRODUCTION</span>
    <span class='footer-dot'>·</span>
    <span>LightGBM · Streamlit</span>
    <span class='footer-dot'>·</span>
    <a href='https://github.com/pavanramkalyanboorla-debug/credit-decision-engine' target='_blank'>GitHub ↗</a>
  </div>
</div>
""", unsafe_allow_html=True)