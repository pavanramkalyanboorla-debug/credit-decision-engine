# src/feature_engineering.py
"""Single, sklearn‑compatible feature engineering transformer."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from .config import FeatureConfig


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Learns capping thresholds from training data and applies all
    feature transformations consistently at inference time.
    Returns both raw and engineered features.
    """

    def __init__(self, config: FeatureConfig = FeatureConfig()):
        self.config = config
        self._cap_util = None
        self._cap_debt = None

    def fit(self, X: pd.DataFrame, y=None):
        self._cap_util = X["RevolvingUtilizationOfUnsecuredLines"].quantile(
            self.config.util_cap_quantile
        )
        self._cap_debt = X["DebtRatio"].quantile(
            self.config.debt_cap_quantile
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self._cap_util is None or self._cap_debt is None:
            raise RuntimeError("Transformer must be fitted before calling transform().")

        X = X.copy()
        # Capping
        X["util_capped"] = X["RevolvingUtilizationOfUnsecuredLines"].clip(upper=self._cap_util)
        X["debt_capped"] = X["DebtRatio"].clip(upper=self._cap_debt)

        # Missing income as a signal
        X["income_missing"] = X["MonthlyIncome"].isnull().astype(int)

        # Log‑transformed income (NaNs preserved for LightGBM)
        X["log_income"] = np.log1p(X["MonthlyIncome"])

        # Utilisation stress relative to income
        X["util_income_interaction"] = X["util_capped"] / (X["MonthlyIncome"] + 1)

        # Cumulative delinquency events
        X["total_past_due_events"] = (
            X["NumberOfTime30-59DaysPastDueNotWorse"]
            + X["NumberOfTime60-89DaysPastDueNotWorse"]
            + X["NumberOfTimes90DaysLate"]
        )

        # Binary distress flag
        X["high_util_flag"] = (X["util_capped"] > self.config.high_util_threshold).astype(int)
        X["any_delinq_flag"] = (X["total_past_due_events"] > 0).astype(int)
        X["high_util_and_delinq"] = (
            (X["high_util_flag"] == 1) & (X["any_delinq_flag"] == 1)
        ).astype(int)

        # Return both raw and engineered features
        all_features = self.config.raw_features + self.config.engineered_features
        return X[all_features]

    def get_feature_names_out(self, input_features=None):
        return self.config.raw_features + self.config.engineered_features