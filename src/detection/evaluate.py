from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def _scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def hard_mask(df: pd.DataFrame, max_rate: float = 0.1) -> np.ndarray:
    return ((df["label_attack"] == 0) | (df["label_attack_rate"] <= max_rate)).to_numpy()


def cross_validate(df: pd.DataFrame, features: list[str], models: dict, k: int = 5, seed: int = 42,
                   groups: str | None = None, label: str = "label_attack") -> pd.DataFrame:
    X = df[features].fillna(0)
    y = df[label].to_numpy()
    hard = hard_mask(df)
    if groups:
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        splits = splitter.split(X, y, df[groups])
    else:
        splits = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(X, y)

    rows = []
    for fold, (tr, te) in enumerate(splits):
        for name, proto in models.items():
            if name == "qber_threshold":
                feat = "ctx_qber_delta" if "ctx_qber_delta" in features and "qber_sampled" not in features else "qber_sampled"
                proto = clone(proto).set_params(feature=feat)
            m = clone(proto).fit(X.iloc[tr], y[tr])
            pred = m.predict(X.iloc[te])
            sc = _scores(m, X.iloc[te])
            h = hard[te]
            rows.append({
                "model": name, "fold": fold,
                "accuracy": accuracy_score(y[te], pred),
                "bal_acc": balanced_accuracy_score(y[te], pred),
                "f1": f1_score(y[te], pred),
                "roc_auc": roc_auc_score(y[te], sc),
                "accuracy_hard": accuracy_score(y[te][h], pred[h]),
            })
    return pd.DataFrame(rows)


def summarize(cv: pd.DataFrame) -> pd.DataFrame:
    g = cv.groupby("model")[["accuracy", "bal_acc", "f1", "roc_auc", "accuracy_hard"]]
    out = g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str)
    return out


def importance(df: pd.DataFrame, features: list[str], model, k: int = 5, seed: int = 42,
               groups: str | None = None, n_repeats: int = 10, label: str = "label_attack") -> pd.DataFrame:
    X = df[features].fillna(0)
    y = df[label].to_numpy()
    if groups:
        splits = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(X, y, df[groups])
    else:
        splits = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(X, y)
    imps = []
    for tr, te in splits:
        m = clone(model).fit(X.iloc[tr], y[tr])
        r = permutation_importance(m, X.iloc[te], y[te], scoring="roc_auc", n_repeats=n_repeats, random_state=seed)
        imps.append(r.importances_mean)
    imps = np.array(imps)
    return (pd.DataFrame({"feature": features, "importance": imps.mean(0), "std": imps.std(0)})
            .sort_values("importance", ascending=False).reset_index(drop=True))
