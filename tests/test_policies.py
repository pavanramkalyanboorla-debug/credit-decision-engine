# tests/test_policies.py
import numpy as np
import pytest
from src.policies import BinaryPolicy, TriagePolicy, analytical_threshold

def test_analytical_threshold():
    assert analytical_threshold(1200, 8000) == pytest.approx(0.1304, abs=0.001)

def test_binary_policy_approve():
    bp = BinaryPolicy()
    assert bp.decide(0.10) == "approve"
    assert bp.decide(0.15) == "decline"

def test_triage_partitions():
    tp = TriagePolicy()
    assert tp.decide(0.10) == "auto_approve"
    assert tp.decide(tp.threshold + tp.band_width / 2) == "manual_review"
    assert tp.decide(tp.threshold + tp.band_width + 0.01) == "auto_decline"