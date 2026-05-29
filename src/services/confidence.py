# src/services/confidence.py
import numpy as np

class DataQualityEstimator:
    """
    Estimates 'Data Quality' based on distance to the training‑data centroid
    in engineered‑feature space. Far outliers → lower quality.
    """
    def __init__(self, training_engineered: np.ndarray):
        self.centroid = training_engineered.mean(axis=0)
        self.std = training_engineered.std(axis=0) + 1e-8

    def assess(self, applicant_engineered: np.ndarray) -> str:
        dist = np.sqrt(((applicant_engineered - self.centroid) / self.std) ** 2).sum()
        if dist < 2.5:
            return "Good"
        elif dist < 5:
            return "Fair"
        else:
            return "Poor"