# src/modeling.py
"""Training, manual calibration, evaluation, artifact export, and calibration visualization."""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve
from lightgbm import LGBMClassifier
import joblib
import matplotlib.pyplot as plt

from .config import ModelConfig, FeatureConfig
from .feature_engineering import CreditFeatureEngineer


def train_and_evaluate(
    df: pd.DataFrame,
    feature_config: FeatureConfig = FeatureConfig(),
    model_config: ModelConfig = ModelConfig(),
):
    """
    Full training pipeline:

    1. Split into train / calibration / test
    2. Engineer features (caps learned from train only)
    3. Train base LightGBM
    4. Manually calibrate (Platt & isotonic) on calibration set
    5. Select best calibration method using calibration set Brier
    6. Export base model, calibrator (if any), engineer, metadata,
       test probabilities, calibration plot, and training engineered sample
    """
    # ── 1. Split ──
    train_val, test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["SeriousDlqin2yrs"]
    )
    train, cal = train_test_split(
        train_val,
        test_size=0.25,
        random_state=42,
        stratify=train_val["SeriousDlqin2yrs"],
    )

    # ── 2. Feature engineering ──
    engineer = CreditFeatureEngineer(feature_config)
    engineer.fit(train)

    X_train, y_train = engineer.transform(train), train["SeriousDlqin2yrs"].astype(int)
    X_cal, y_cal = engineer.transform(cal), cal["SeriousDlqin2yrs"].astype(int)
    X_test, y_test = engineer.transform(test), test["SeriousDlqin2yrs"].astype(int)

    # ── 3. Train base LightGBM ──
    lgbm = LGBMClassifier(**model_config.__dict__)
    lgbm.fit(X_train, y_train)

    # ── 4. Manual calibration on calibration set ──
    train_preds = lgbm.predict_proba(X_cal)[:, 1]

    # Platt scaling (logistic regression on base model scores)
    platt_calibrator = LogisticRegression(solver="lbfgs")
    platt_calibrator.fit(train_preds.reshape(-1, 1), y_cal)

    # Isotonic regression
    iso_calibrator = IsotonicRegression(out_of_bounds="clip")
    iso_calibrator.fit(train_preds, y_cal)

    # Helper to apply calibrator to any probabilities
    def calibrate(probs, method):
        if method == "platt":
            return platt_calibrator.predict_proba(probs.reshape(-1, 1))[:, 1]
        elif method == "isotonic":
            return iso_calibrator.predict(probs)
        else:
            return probs

    # ── 5. Select best calibration method using calibration set Brier ──
    # Note: calibrators were also fit on the same calibration set,
    # so this is a simple holdout comparison, not a fully independent selection.
    cal_prob_uncal = lgbm.predict_proba(X_cal)[:, 1]
    brier_cal_uncal = brier_score_loss(y_cal, cal_prob_uncal)
    brier_cal_platt = brier_score_loss(y_cal, calibrate(cal_prob_uncal, "platt"))
    brier_cal_iso = brier_score_loss(y_cal, calibrate(cal_prob_uncal, "isotonic"))

    briers_cal = {"uncalibrated": brier_cal_uncal, "platt": brier_cal_platt, "isotonic": brier_cal_iso}
    best_method = min(briers_cal, key=briers_cal.get)

    # Then evaluate final model on test set for reporting
    test_prob_uncal = lgbm.predict_proba(X_test)[:, 1]
    test_prob_best = calibrate(test_prob_uncal, best_method)

    metrics = {
        "roc_auc": roc_auc_score(y_test, test_prob_best),
        "pr_auc": average_precision_score(y_test, test_prob_best),
        "brier": brier_score_loss(y_test, test_prob_best),
        "calibration_method": best_method,
        "brier_cal_uncal": brier_cal_uncal,
        "brier_cal_platt": brier_cal_platt,
        "brier_cal_iso": brier_cal_iso,
    }

    # ── 6. Export artifacts ──
    os.makedirs("artifacts", exist_ok=True)

    # Base model
    joblib.dump(lgbm, "artifacts/base_model.pkl")
    # Engineer
    joblib.dump(engineer, "artifacts/feature_engineer.pkl")
    # Calibrator (if used)
    if best_method != "uncalibrated":
        if best_method == "platt":
            joblib.dump(platt_calibrator, "artifacts/calibrator.pkl")
        else:
            joblib.dump(iso_calibrator, "artifacts/calibrator.pkl")
    # Metadata
    joblib.dump(metrics, "artifacts/model_metadata.pkl")
    # Test probabilities for policy optimizer
    joblib.dump(test_prob_best, "artifacts/test_probs.pkl")

    # ── 7. Training engineered sample for Data Quality estimator ──
    # Save a subset (up to 5000 rows) of the engineered training features
    sample_size = min(5000, len(X_train))
    np.save("artifacts/training_engineered_sample.npy", X_train.values[:sample_size])

    # ── 8. Calibration curve visualization (test set, best method) ──
    fig, ax = plt.subplots(figsize=(6, 6))
    # Uncalibrated
    prob_true_uncal, prob_pred_uncal = calibration_curve(
        y_test, test_prob_uncal, n_bins=10, strategy="quantile"
    )
    ax.plot(prob_pred_uncal, prob_true_uncal, marker="o", label="Uncalibrated")
    # Calibrated (best)
    prob_true_cal, prob_pred_cal = calibration_curve(
        y_test, test_prob_best, n_bins=10, strategy="quantile"
    )
    ax.plot(prob_pred_cal, prob_true_cal, marker="s", label=f"Calibrated ({best_method})")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Reliability diagram (test set)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("artifacts/calibration_curve.png")
    plt.close()

    return metrics


# ── Entrypoint for `python -m src.modeling` ──
if __name__ == "__main__":
    df = pd.read_csv("data/cs-training.csv")
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    metrics = train_and_evaluate(df)
    print("\nTraining complete:")
    for k, v in metrics.items():
        print(f"{k}: {v}")