import joblib
import pandas as pd

from . import config


def faixa(prob):
    for low, high, label in config.RISK_BANDS:
        if low <= prob < high:
            return label
    return "ALTO"


class RiskScorer:
    def __init__(self, model_path=None):
        self.model = joblib.load(model_path or config.MODEL_PATH)

    def predict(self, X):
        X = X.drop(columns=[c for c in config.DROP_COLS if c in X.columns],
                   errors="ignore")
        proba = self.model.predict_proba(X)   # [P(0), P(1)]
        p_def = proba[:, 1]
        return pd.DataFrame({
            "prob_adimplente": proba[:, 0].round(4),
            "prob_inadimplente": p_def.round(4),
            "score": (p_def * 1000).round(0).astype(int),
            "faixa_risco": [faixa(p) for p in p_def],
            "predicao": (p_def >= 0.5).astype(int),
        })

    def predict_one(self, cliente):
        return self.predict(pd.DataFrame([cliente])).iloc[0].to_dict()
