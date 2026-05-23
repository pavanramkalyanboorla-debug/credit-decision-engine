# src/policies.py
"""Binary and triage decision policies with EMV optimization."""

import numpy as np
from itertools import product
from .config import BusinessConfig, TriageConfig, ConstraintsConfig


# ═══════════════════════════════════════════════════════
# EMV helpers
# ═══════════════════════════════════════════════════════
def expected_emv(probs, threshold, profit=1200, lgd=8000):
    """Ex‑ante portfolio EMV and approval rate."""
    approve = probs < threshold
    approved_probs = probs[approve]
    n = len(probs)
    if n == 0:
        return 0.0, 0.0, 0.0
    portfolio_emv = (
        (1 - approved_probs) * profit - approved_probs * lgd
    ).sum() / n
    approval_rate = approve.mean()
    emv_per_approved = portfolio_emv / approval_rate if approval_rate > 0 else 0.0
    return portfolio_emv, approval_rate, emv_per_approved


def analytical_threshold(profit=1200, lgd=8000):
    """Closed‑form break‑even PD threshold."""
    return profit / (profit + lgd)


# ═══════════════════════════════════════════════════════
# Binary Policy
# ═══════════════════════════════════════════════════════
class BinaryPolicy:
    def __init__(self, business: BusinessConfig = BusinessConfig()):
        self.profit = business.profit_per_loan
        self.lgd = business.loss_given_default
        self.threshold = analytical_threshold(self.profit, self.lgd)

    def decide(self, pd: float) -> str:
        return "approve" if pd < self.threshold else "decline"

    def evaluate(self, probs, y_true=None):
        emv, approval_rate, emv_per_app = expected_emv(
            probs, self.threshold, self.profit, self.lgd
        )
        return {
            "emv": emv,
            "approval_rate": approval_rate,
            "threshold": self.threshold,
        }


# ═══════════════════════════════════════════════════════
# Triage Policy (capacity‑constrained manual review)
# ═══════════════════════════════════════════════════════
class TriagePolicy:
    """
    Capacity‑constrained manual review band.
    Reviewer behaviour is simulated with a simple parametric model (not learned).
    """

    def __init__(
        self,
        business: BusinessConfig = BusinessConfig(),
        triage: TriageConfig = TriageConfig(),
    ):
        self.profit = business.profit_per_loan
        self.lgd = business.loss_given_default
        self.threshold = analytical_threshold(self.profit, self.lgd)
        self.band_width = triage.band_width
        self.max_reviews = triage.max_reviews
        self.base_intercept = triage.base_intercept
        self.alpha_intercept = triage.alpha_intercept
        self.false_decline = triage.false_decline_rate
        self.review_cost = business.review_cost

    def _intercept_rate(self, pd_vals):
        return np.clip(self.base_intercept + self.alpha_intercept * pd_vals, 0.0, 1.0)

    def decide(self, pd: float) -> str:
        if pd < self.threshold:
            return "auto_approve"
        elif pd < self.threshold + self.band_width:
            return "manual_review"
        else:
            return "auto_decline"

    def evaluate(self, probs):
        n = len(probs)
        t_decline = self.threshold + self.band_width
        auto_mask = probs < self.threshold
        review_mask = (probs >= self.threshold) & (probs < t_decline)

        # Auto‑approve
        auto_emv = (
            (1 - probs[auto_mask]) * self.profit - probs[auto_mask] * self.lgd
        ).sum()

        # Review band (capacity‑constrained)
        review_probs = probs[review_mask]
        review_indices = np.where(review_mask)[0]
        if len(review_probs) > self.max_reviews:
            top_idx = np.argsort(review_probs)[::-1][: self.max_reviews]
            review_probs = review_probs[top_idx]
            review_indices = review_indices[top_idx]

        if len(review_probs) > 0:
            intercept = self._intercept_rate(review_probs)
            good_emv = (1 - review_probs) * (1 - self.false_decline) * self.profit
            bad_emv = review_probs * (1 - intercept) * self.lgd
            review_emv = (good_emv - bad_emv - self.review_cost).sum()
        else:
            review_emv = 0.0

        portfolio_emv = (auto_emv + review_emv) / n
        return {
            "emv": portfolio_emv,
            "auto_approve_rate": auto_mask.sum() / n,
            "review_rate": len(review_indices) / n,
            "decline_rate": 1.0 - (auto_mask.sum() + len(review_indices)) / n,
            "default_rate_approved": probs[auto_mask].mean() if auto_mask.sum() > 0 else 0.0,
            "threshold": self.threshold,
        }


# ═══════════════════════════════════════════════════════
# Constrained Policy Optimization
# ═══════════════════════════════════════════════════════
def optimize_policy(
    probs,
    profit=1200,
    lgd=8000,
    constraints: ConstraintsConfig = ConstraintsConfig(),
):
    """Grid search over thresholds & band widths, returning the best feasible policy."""
    thresholds = np.linspace(0.05, 0.20, 16)
    band_widths = np.linspace(0.01, 0.08, 8)
    best = None
    best_emv = -np.inf

    for th, bw in product(thresholds, band_widths):
        business = BusinessConfig(profit_per_loan=profit, loss_given_default=lgd)
        triage_cfg = TriageConfig(band_width=bw)
        policy = TriagePolicy(business, triage_cfg)
        policy.threshold = th  # override analytical threshold for search
        result = policy.evaluate(probs)

        if (
            result["default_rate_approved"] <= constraints.max_default_rate
            and (result["auto_approve_rate"] + result["review_rate"])
            >= constraints.min_approval_rate
            and result["review_rate"] <= constraints.max_review_rate
        ):
            if result["emv"] > best_emv:
                best_emv = result["emv"]
                best = (th, bw, result)
    return best