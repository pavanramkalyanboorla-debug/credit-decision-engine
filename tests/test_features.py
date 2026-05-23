# tests/test_features.py
import pytest
import pandas as pd
from src.feature_engineering import CreditFeatureEngineer
from src.config import FeatureConfig

def test_engineer_fit_transform():
    config = FeatureConfig()
    engineer = CreditFeatureEngineer(config)
    df = pd.read_csv("data/cs-training.csv")
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    engineer.fit(df)
    X = engineer.transform(df)
    assert X.shape[1] == len(config.raw_features) + len(config.engineered_features)
    assert not X.isnull().all().all()  # some columns may have NaN but not all