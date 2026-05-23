# src/config.py
"""Central configuration for the Credit Decision Engine."""

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class FeatureConfig:
    raw_features: List[str] = field(default_factory=lambda: [
        "RevolvingUtilizationOfUnsecuredLines", "age",
        "NumberOfTime30-59DaysPastDueNotWorse", "DebtRatio",
        "MonthlyIncome", "NumberOfOpenCreditLinesAndLoans",
        "NumberOfTimes90DaysLate", "NumberRealEstateLoansOrLines",
        "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfDependents"
    ])
    engineered_features: List[str] = field(default_factory=lambda: [
        "util_capped", "debt_capped", "income_missing", "log_income",
        "util_income_interaction", "total_past_due_events",
        "high_util_and_delinq"
    ])
    util_cap_quantile: float = 0.99
    debt_cap_quantile: float = 0.99
    high_util_threshold: float = 0.8


@dataclass(frozen=True)
class ModelConfig:
    n_estimators: int = 100
    max_depth: int = 6
    learning_rate: float = 0.05
    random_state: int = 42
    verbose: int = -1


@dataclass(frozen=True)
class BusinessConfig:
    profit_per_loan: float = 1200.0
    loss_given_default: float = 8000.0
    review_cost: float = 150.0


@dataclass(frozen=True)
class TriageConfig:
    band_width: float = 0.04
    max_reviews: int = 1000
    base_intercept: float = 0.3
    alpha_intercept: float = 2.0
    false_decline_rate: float = 0.05


@dataclass(frozen=True)
class ConstraintsConfig:
    max_default_rate: float = 0.08
    min_approval_rate: float = 0.45
    max_review_rate: float = 0.10