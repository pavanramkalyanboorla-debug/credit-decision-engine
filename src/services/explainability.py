# src/services/explainability.py
import shap
import matplotlib.pyplot as plt
import pandas as pd

class ShapExplainer:
    """Caches the SHAP explainer for fast repeated use."""
    def __init__(self, base_model, feature_engineer):
        self.base_model = base_model
        self.engineer = feature_engineer
        self.explainer = shap.TreeExplainer(base_model)

    def explain(self, raw_df: pd.DataFrame):
        X_eng = self.engineer.transform(raw_df)
        shap_values = self.explainer.shap_values(X_eng)
        if isinstance(shap_values, list):                     # binary classification
            vals = shap_values[1]
            base = self.explainer.expected_value[1] if isinstance(self.explainer.expected_value, list) else self.explainer.expected_value
        else:
            vals = shap_values
            base = self.explainer.expected_value
        return shap.Explanation(values=vals[0], base_values=base,
                                data=X_eng.iloc[0], feature_names=X_eng.columns.tolist())


def plot_waterfall(exp, max_display=5):
    """Small, clean waterfall – only top contributors."""
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    fig = plt.gcf()
    return fig