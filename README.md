---
title: Credit Decision Engine
emoji: 💰
colorFrom: indigo
colorTo: gray
sdk: docker
pinned: true
---

# Credit Decision Engine

> A calibrated credit-risk and policy simulation system built around the separation of probability estimation and lending decisions.

Traditional credit-risk projects stop at estimating default probability.

This project focuses on the operational layer that comes after prediction:
- calibrated probability estimation,
- decision policies,
- manual-review workflows,
- portfolio constraints,
- and expected monetary value optimisation.

The core architectural idea is that **models estimate risk, policies decide actions, and constraints govern operations**. Each layer is independent and replaceable.

A core design goal is deterministic training-serving consistency: the exact fitted feature-engineering artifact used during training is serialized and reused unchanged during inference, API serving, and the dashboard.

---

## Results

Evaluated on a held-out test set.

| Metric | Value |
|---|---|
| ROC-AUC | 0.868 |
| PR-AUC | 0.393 |
| Brier Score | 0.0488 |
| Selected Calibration | Isotonic Regression |

Calibration method was selected using a dedicated calibration split — not the test set — to avoid leakage.

These metrics evaluate the probability-estimation layer only. Portfolio performance is evaluated separately through EMV optimisation and policy constraint satisfaction.

---

## Business Motivation

| Outcome | Value |
|---|---|
| Approved loan (no default) | +$1,200 |
| Approved loan (defaults) | −$8,000 |
| Analytical break-even threshold | 0.13 |

A 0.5 classification threshold is economically irrational under asymmetric payoff. The goal is not a better classifier — it is a better decision system.

Poorly calibrated probabilities lead directly to incorrect lending thresholds, distorted EMV calculations, and unstable approval policies.

---

## Architecture

```
Applicant Data
      ↓
Feature Engineering
(serialized sklearn transformer)
      ↓
LightGBM Risk Model
      ↓
Probability Calibration
(Platt / Isotonic)
      ↓
Decision Layer
 ├── Binary Policy
 └── Triage Policy
      ↓
Portfolio Constraints
(default rate / approval rate / review capacity)
      ↓
EMV Optimisation
```

```
Artifacts
 ├── base_model.pkl
 ├── calibrator.pkl
 ├── feature_engineer.pkl
 └── metadata.pkl
```

---

## System Design Goals

This project was designed to address several common ML system failure modes:

- **Training / inference inconsistency** — a single serialized feature-engineering transformer is reused across training, serving, and the UI.
- **Uncalibrated probability outputs** — LightGBM scores are calibrated using Platt scaling or isotonic regression, selected by Brier score on a held-out split.
- **Tightly coupled business logic** — policies are fully separated from the model layer; neither layer requires changes when the other is updated.
- **Non-deterministic inference behaviour** — artifacts are versioned and loaded once at startup; given identical artifacts and inputs, the system produces deterministic outputs across local execution, Docker, and cloud deployment.
- **Constraint-unaware optimisation** — portfolio decisions respect approval-rate, default-rate, and review-capacity limits simultaneously.

---

## System Components

### Calibrated PD Estimation
- LightGBM trained on raw and engineered features via a single sklearn transformer
- Platt scaling and isotonic regression both fit on a dedicated calibration split
- Method selected by Brier score; lower-scoring calibrator serialized as the calibration artifact

### Binary Policy
- Computes EMV-optimal approve/decline threshold analytically
- Business economics (profit, loss) are configurable in `config.py`
- Entirely independent from the predictive model

### Triage Policy
- Adds a manual-review band between two thresholds
- Reviewer behaviour simulated with a parametric model
- Daily review capacity enforced as a hard constraint

### Constraint-Aware Policy Search
- Grid search over thresholds and band widths
- Constraints: maximum portfolio default rate, minimum approval rate, maximum daily review volume
- Uses real test-set probabilities saved during training — no recomputation, no leakage

---

## Model Lifecycle

```
Training
    ↓
Artifact Export
    ↓
Inference Pipeline
    ↓
Policy Evaluation
    ↓
Portfolio Optimisation
```

---

## Repository Structure

```
src/
├── config.py               # Typed configuration: features, model, business rules, constraints
├── feature_engineering.py  # Serialized sklearn transformer — used everywhere
├── modeling.py             # Training, calibration, evaluation, artifact export
├── policies.py             # Binary & triage policy logic + EMV evaluation
├── inference_pipeline.py   # Deterministic inference entry point
├── serving_api.py          # FastAPI serving layer
└── streamlit_app.py        # Thin dashboard layer (no business logic)
```

---

## Quick Start

**Prerequisites**

```bash
pip install uv
cd credit-decision-engine
uv sync
```

Place the dataset at `data/cs-training.csv`.

**Train**

```bash
make train
# or: uv run python -m src.modeling
```

**Test**

```bash
make test
# or: uv run pytest tests/
```

**Dashboard**

```bash
make run-ui
# or: uv run streamlit run src/streamlit_app.py
# → http://localhost:7860
```

**API**

```bash
make run-api
# or: uv run uvicorn src.serving_api:app --host 0.0.0.0 --port 8000
# → http://localhost:8000/docs
```

Key endpoints: `/predict_pd`, `/decision/binary`, `/decision/triage`

**Docker**

```bash
make docker-build
docker run -p 7860:7860 credit-decision-engine
```

---

## Key Design Decisions

**Expected Monetary Value over Accuracy**
The optimisation target is portfolio EMV, not classification accuracy or AUC. Under asymmetric payoff, a default threshold of 0.5 is economically invalid.

**Calibration as a Separate Layer**
Raw gradient boosting scores are not reliable probabilities. Calibration is an independent artifact — Platt scaling and isotonic regression are both evaluated, and the better-calibrated method is selected using Brier score on a dedicated split.

**Policy Layer Decoupling**
Business policy is intentionally separated from the predictive model. Changing approval thresholds, adjusting review capacity, or tightening default-rate caps requires no retraining. Retraining requires no policy changes.

---

## Design Tradeoffs & Simplifications

This project focuses on decision-system architecture rather than production credit modelling.

Intentional simplifications:
- Fixed profit/loss assumptions across borrowers (no loan-size weighting)
- Simplified parametric reviewer behaviour — not learned from data
- No temporal drift monitoring or scheduled recalibration
- No fairness or regulatory bias analysis
- Single-period portfolio optimisation

These tradeoffs keep the project focused on calibration, policy abstraction, and the decision-layer architecture.

---

## What This Project Is Not

This is not a production credit underwriting system.

The project intentionally simplifies borrower economics, reviewer behaviour, temporal drift handling, fairness and compliance analysis, and macroeconomic dynamics.

The focus is the architecture of calibrated decision systems: probability estimation, policy abstraction, and constraint-aware optimisation.

---

## Potential Failure Modes

Scenarios that would require additional safeguards in production:

- **Population drift** — shifts in applicant characteristics degrade calibration over time
- **Regime change** — macroeconomic shocks alter default rates independently of applicant features
- **Feedback loops** — approval policy changes the distribution of future applicants
- **Reviewer inconsistency** — the parametric review model assumes stable human behaviour

These risks are partially mitigated by the layered architecture: calibration, policy logic, and portfolio constraints can each be updated independently without a full system rebuild.

---

## Tech Stack

- **Model:** LightGBM, scikit-learn
- **Serving:** FastAPI, Uvicorn
- **UI:** Streamlit
- **Packaging:** `uv`, Docker
- **Testing:** pytest

---

## License

MIT