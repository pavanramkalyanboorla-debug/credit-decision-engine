# src/inference_pipeline.py
"""Unified inference pipeline – loads fitted engineer, base model, and optional calibrator."""

import joblib
import numpy as np
import pandas as pd


class InferencePipeline:
    """
    Loads all required artifacts and produces calibrated PDs.
    Structure:
      raw_df → engineer.transform() → base_model.predict_proba() →
      (if calibrator) calibrate → final PDs
    """

    def __init__(self, artifacts_dir: str = "artifacts"):
        self.engineer = joblib.load(f"{artifacts_dir}/feature_engineer.pkl")
        self.base_model = joblib.load(f"{artifacts_dir}/base_model.pkl")

        metadata = joblib.load(f"{artifacts_dir}/model_metadata.pkl")
        self.calibration_method = metadata.get("calibration_method", "uncalibrated")

        if self.calibration_method != "uncalibrated":
            self.calibrator = joblib.load(f"{artifacts_dir}/calibrator.pkl")
        else:
            self.calibrator = None

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return calibrated probability of default for each applicant."""
        X_feat = self.engineer.transform(X)
        base_probs = self.base_model.predict_proba(X_feat)[:, 1]

        if self.calibrator is not None:
            if self.calibration_method == "platt":
                # Platt: logistic regression expects 2D input
                return self.calibrator.predict_proba(base_probs.reshape(-1, 1))[:, 1]
            else:  # isotonic
                return self.calibrator.predict(base_probs)
        return base_probs