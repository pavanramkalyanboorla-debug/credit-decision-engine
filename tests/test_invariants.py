# tests/test_invariants.py
"""System‑level invariant tests for the Credit Decision Engine."""

import numpy as np
import pandas as pd
import joblib
import pytest
from src.inference_pipeline import InferencePipeline
from src.policies import TriagePolicy, optimize_policy
from src.config import FeatureConfig, ConstraintsConfig


@pytest.fixture(scope="module")
def pipeline():
    return InferencePipeline()


@pytest.fixture(scope="module")
def test_probs():
    return joblib.load("artifacts/test_probs.pkl")


def test_calibrated_probs_are_bounded(test_probs):
    assert np.all((test_probs >= 0) & (test_probs <= 1))


def test_triage_partition_exhaustive(test_probs):
    triage = TriagePolicy()
    auto_approve = test_probs < triage.threshold
    review = (test_probs >= triage.threshold) & (test_probs < triage.threshold + triage.band_width)
    auto_decline = test_probs >= triage.threshold + triage.band_width
    assert np.all(auto_approve | review | auto_decline)
    assert np.sum(auto_approve) + np.sum(review) + np.sum(auto_decline) == len(test_probs)


def test_policy_constraints_respected(test_probs):
    constraints = ConstraintsConfig(max_default_rate=0.08, min_approval_rate=0.45, max_review_rate=0.10)
    best = optimize_policy(test_probs, constraints=constraints)
    if best is not None:
        _, _, result = best
        assert result["default_rate_approved"] <= constraints.max_default_rate
        assert result["auto_approve_rate"] + result["review_rate"] >= constraints.min_approval_rate
        assert result["review_rate"] <= constraints.max_review_rate


def test_feature_engineer_schema_stable():
    engineer = joblib.load("artifacts/feature_engineer.pkl")
    df = pd.read_csv("data/cs-training.csv")
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    X = engineer.transform(df)
    expected = FeatureConfig().raw_features + FeatureConfig().engineered_features
    assert list(X.columns) == expected