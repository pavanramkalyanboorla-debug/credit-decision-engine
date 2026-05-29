# src/services/monitoring.py
import numpy as np
from scipy.stats import ks_2samp

def psi(expected, actual, n_bins=10):
    """Population Stability Index between two distributions."""
    breakpoints = np.quantile(expected, np.linspace(0, 1, n_bins+1))
    expected_binned = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_binned   = np.histogram(actual, breakpoints)[0] / len(actual)
    expected_binned = np.where(expected_binned == 0, 1e-6, expected_binned)
    actual_binned   = np.where(actual_binned   == 0, 1e-6, actual_binned)
    return np.sum((actual_binned - expected_binned) * np.log(actual_binned / expected_binned))


def feature_drift(reference_df, current_df, features):
    """KS statistic for each feature."""
    drift = {}
    for feat in features:
        stat, p = ks_2samp(reference_df[feat].dropna(), current_df[feat].dropna())
        drift[feat] = {'ks_stat': stat, 'p_value': p}
    return drift