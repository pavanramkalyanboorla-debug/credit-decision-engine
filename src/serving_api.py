# src/serving_api.py
"""FastAPI decision endpoints – clean external field names, no business logic."""

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from .inference_pipeline import InferencePipeline
from .policies import BinaryPolicy, TriagePolicy

app = FastAPI(title="Credit Decision Engine")

# ── Load once at startup ──
try:
    pipeline = InferencePipeline()
    binary_policy = BinaryPolicy()
    triage_policy = TriagePolicy()
except FileNotFoundError as e:
    pipeline = None
    startup_error = str(e)
else:
    startup_error = None


# ── Mapping from external API fields to internal dataset column names ──
COLUMN_MAPPING = {
    "revolving_utilization": "RevolvingUtilizationOfUnsecuredLines",
    "age": "age",
    "num_30_59_late": "NumberOfTime30-59DaysPastDueNotWorse",
    "debt_ratio": "DebtRatio",
    "monthly_income": "MonthlyIncome",
    "open_credit_lines": "NumberOfOpenCreditLinesAndLoans",
    "num_90_late": "NumberOfTimes90DaysLate",
    "real_estate_loans": "NumberRealEstateLoansOrLines",
    "num_60_89_late": "NumberOfTime60-89DaysPastDueNotWorse",
    "dependents": "NumberOfDependents",
}


# ── Request / Response schemas ──
class ApplicantRequest(BaseModel):
    revolving_utilization: float
    age: int
    num_30_59_late: int
    debt_ratio: float
    monthly_income: Optional[float] = None
    open_credit_lines: int
    num_90_late: int
    real_estate_loans: int
    num_60_89_late: int
    dependents: Optional[float] = None


class DecisionResponse(BaseModel):
    pd_default: float
    decision: str
    threshold_used: float
    expected_emv: float


# ── Helper to convert external fields to internal columns ──
def _to_internal_df(applicant: ApplicantRequest) -> pd.DataFrame:
    data = {}
    for ext_key, int_key in COLUMN_MAPPING.items():
        data[int_key] = getattr(applicant, ext_key)
    return pd.DataFrame([data])


# ── Endpoints ──
@app.post("/predict_pd", response_model=DecisionResponse)
def predict_pd(applicant: ApplicantRequest):
    """Binary approve/decline based on analytical threshold."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {startup_error}")
    df = _to_internal_df(applicant)
    pd_val = float(pipeline.predict_proba(df)[0])
    decision = binary_policy.decide(pd_val)
    emv = (
        (1 - pd_val) * binary_policy.profit - pd_val * binary_policy.lgd
        if decision == "approve"
        else 0.0
    )
    return DecisionResponse(
        pd_default=pd_val,
        decision=decision,
        threshold_used=binary_policy.threshold,
        expected_emv=emv,
    )


@app.post("/decision/binary", response_model=DecisionResponse)
def binary_decision(applicant: ApplicantRequest):
    """Alias for /predict_pd."""
    return predict_pd(applicant)


@app.post("/decision/triage", response_model=DecisionResponse)
def triage_decision(applicant: ApplicantRequest):
    """Triage decision with manual‑review band."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {startup_error}")
    df = _to_internal_df(applicant)
    pd_val = float(pipeline.predict_proba(df)[0])
    decision = triage_policy.decide(pd_val)
    if decision == "auto_approve":
        emv = (1 - pd_val) * triage_policy.profit - pd_val * triage_policy.lgd
    elif decision == "manual_review":
        emv = -triage_policy.review_cost
    else:
        emv = 0.0
    return DecisionResponse(
        pd_default=pd_val,
        decision=decision,
        threshold_used=triage_policy.threshold,
        expected_emv=emv,
    )