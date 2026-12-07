from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class QBERThreshold(BaseEstimator, ClassifierMixin):

    def __init__(self, feature: str = "qber_sampled"):
        self.feature = feature

    def fit(self, X, y):
        vals = X[self.feature].to_numpy()
        y = np.asarray(y)
        cands = np.unique(vals)
        accs = [((vals > t).astype(int) == y).mean() for t in cands]
        self.threshold_ = float(cands[int(np.argmax(accs))])
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return (X[self.feature].to_numpy() > self.threshold_).astype(int)

    def decision_function(self, X):
        return X[self.feature].to_numpy() - self.threshold_


def get_models(seed: int = 42) -> dict:
    return {
        "qber_threshold": QBERThreshold(),
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1),
        "grad_boost": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed),
    }


MODEL_NAMES = {
    "qber_threshold": "QBER eşiği",
    "logreg": "Lojistik Regresyon",
    "random_forest": "Random Forest",
    "grad_boost": "Gradient Boosting",
}
