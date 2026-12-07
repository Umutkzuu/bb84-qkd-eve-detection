from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict

from detection.classical import QBERThreshold, get_models
from detection.features import FEATURES_STREAM, FEATURES_V2
from detection.quantum import QuantumKernelSVC, pca_logreg

from .phase1 import INK, INK_2, _style

C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY = "#9c9c9c"
TARGET_FPR = 0.05


def _tuning(root: Path) -> dict:
    return json.loads((root / "results/phase4_tuning.json").read_text())


def frozen_models(root: Path):
    tun = _tuning(root)
    sel = json.loads((root / "results/phase4_selected_info.json").read_text())
    qs = tun["sessions"]["qsvc"]["best_params"]
    cl = get_models()
    sessions = {
        "QBER eşiği": (QBERThreshold(), ["qber_sampled"]),
        "LogReg (v2)": (cl["logreg"], FEATURES_V2),
        "Random Forest (v2)": (cl["random_forest"], FEATURES_V2),
        "Gradient Boosting (v2)": (cl["grad_boost"], FEATURES_V2),
        "LogReg (PCA-4)": (pca_logreg(4), FEATURES_V2),
        "QSVC (PCA-4, 4 qubit)": (QuantumKernelSVC(n_components=4, **qs), FEATURES_V2),
    }
    cols = tuple(sel["columns"])
    streams = {
        "QBER eşiği": (QBERThreshold(), ["qber_sampled"]),
        "LogReg (v2, bağlamsız)": (cl["logreg"], FEATURES_V2),
        "LogReg (v2 + bağlam)": (cl["logreg"], FEATURES_V2 + FEATURES_STREAM),
        "Random Forest (v2 + bağlam)": (cl["random_forest"], FEATURES_V2 + FEATURES_STREAM),
        "QSVC (seçilmiş 4, 4 qubit)": (QuantumKernelSVC(columns=cols, **sel["qsvc_params"]), FEATURES_V2 + FEATURES_STREAM),
        "CUSUM (etiketsiz)": (None, ["ctx_cusum"]),
    }
    return sessions, streams


def _score(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)[:, 1]
    return m.decision_function(X)


def _oof_threshold(model, X, y, groups=None, fpr=TARGET_FPR, seed=0):
    if groups is not None:
        cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups))
    else:
        cv = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    oof = np.empty(len(y))
    for tr, te in cv:
        m = clone(model).fit(X.iloc[tr], y[tr])
        oof[te] = _score(m, X.iloc[te])
    return float(np.quantile(oof[y == 0], 1 - fpr))


def final_evaluation(train: pd.DataFrame, test: pd.DataFrame, models: dict, groups: str | None = None,
                     cusum_h: float = 8.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    y_tr, y_te = train.label_attack.to_numpy(), test.label_attack.to_numpy()
    rows, scores = [], {"label_attack": y_te, "label_attack_rate": test.label_attack_rate.to_numpy(),
                        "label_attack_type": test.label_attack_type.to_numpy()}
    if groups:
        scores[groups] = test[groups].to_numpy()
    for name, (model, feats) in models.items():
        Xtr, Xte = train[feats].fillna(0), test[feats].fillna(0)
        if model is None:
            s = Xte[feats[0]].to_numpy()
            thr_default = thr5 = cusum_h
            t_fit, t_pred = 0.0, 0.0
        else:
            t0 = time.perf_counter(); m = clone(model).fit(Xtr, y_tr); t_fit = time.perf_counter() - t0
            t0 = time.perf_counter(); s = _score(m, Xte); t_pred = time.perf_counter() - t0
            thr_default = 0.5 if hasattr(m, "predict_proba") else 0.0
            thr5 = _oof_threshold(model, Xtr, y_tr, train[groups] if groups else None)
        pred = (s > thr_default).astype(int)
        pred5 = (s > thr5).astype(int)
        scores[name] = s
        rows.append({
            "model": name, "roc_auc": roc_auc_score(y_te, s), "accuracy": accuracy_score(y_te, pred),
            "bal_acc": balanced_accuracy_score(y_te, pred), "f1": f1_score(y_te, pred),
            "tpr_at_fpr5": pred5[y_te == 1].mean(), "fpr_realized": pred5[y_te == 0].mean(),
            "thr_fpr5": thr5, "fit_s": t_fit, "predict_ms_per_session": 1000 * t_pred / len(y_te),
        })
    return pd.DataFrame(rows), pd.DataFrame(scores)


def bootstrap_ci(scores: pd.DataFrame, models: list[str], groups: str | None = None, n_boot: int = 1000,
                 seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = scores.label_attack.to_numpy()
    if groups:
        ids = scores[groups].to_numpy()
        uniq = np.unique(ids)
        idx_by = {g: np.flatnonzero(ids == g) for g in uniq}
    out = {m: [] for m in models}
    diffs = {}
    for _ in range(n_boot):
        if groups:
            pick = rng.choice(uniq, len(uniq), replace=True)
            idx = np.concatenate([idx_by[g] for g in pick])
        else:
            idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        for m in models:
            out[m].append(roc_auc_score(y[idx], scores[m].to_numpy()[idx]))
    rows = []
    for m in models:
        a = np.array(out[m])
        rows.append({"model": m, "auc_ci_low": np.quantile(a, 0.025), "auc_ci_high": np.quantile(a, 0.975)})
    return pd.DataFrame(rows), {m: np.array(v) for m, v in out.items()}


def paired_diff(boot: dict, a: str, b: str) -> dict:
    d = boot[a][: len(boot[b])] - boot[b][: len(boot[a])]
    return {"a": a, "b": b, "mean_diff": float(d.mean()), "ci_low": float(np.quantile(d, 0.025)),
            "ci_high": float(np.quantile(d, 0.975)), "p_a_le_b": float((d <= 0).mean())}


def detection_by_rate(scores: pd.DataFrame, summary: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    thr = dict(zip(summary.model, summary.thr_fpr5))
    att = scores[scores.label_attack == 1]
    for m in models:
        for (typ, r), g in att.groupby(["label_attack_type", "label_attack_rate"]):
            rows.append({"model": m, "attack_type": typ, "rate": r, "n": len(g), "tpr": (g[m] > thr[m]).mean()})
        rows.append({"model": m, "attack_type": "none", "rate": 0.0,
                     "n": int((scores.label_attack == 0).sum()),
                     "tpr": (scores[scores.label_attack == 0][m] > thr[m]).mean()})
    return pd.DataFrame(rows)


def plot_final_auc(summary: pd.DataFrame, ci: pd.DataFrame, title: str, quantum_prefix=("QSVC",)):
    d = summary.merge(ci, on="model")
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(d) + 1.9))
    y = np.arange(len(d))[::-1]
    cols = [C2 if m.startswith(quantum_prefix) else (GRAY if m.startswith(("QBER", "CUSUM")) else C1) for m in d.model]
    ax.barh(y, d.roc_auc, color=cols, height=0.62)
    ax.errorbar(d.roc_auc, y, xerr=[d.roc_auc - d.auc_ci_low, d.auc_ci_high - d.roc_auc], fmt="none",
                ecolor=INK_2, lw=1, capsize=3)
    for yi, (a, hi) in zip(y, zip(d.roc_auc, d.auc_ci_high)):
        ax.text(hi + 0.006, yi, f"{a:.3f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, d.model)
    ax.set_xlim(0.5, 1.0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GRAY, label="Ders kitabı / etiketsiz"), Patch(color=C1, label="Klasik ML"),
                       Patch(color=C2, label="Kuantum ML (statevector)")], frameon=False, loc="upper center",
              bbox_to_anchor=(0.4, -0.16), ncol=3, fontsize=9)
    _style(ax, title, "ROC-AUC (test seti, %95 bootstrap GA)", "")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_roc(scores: pd.DataFrame, models: list[str], title: str):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    y = scores.label_attack.to_numpy()
    palette = [GRAY, C1, C3, C2, C4, INK_2]
    for m, col in zip(models, palette):
        fpr, tpr, _ = roc_curve(y, scores[m])
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{m} ({roc_auc_score(y, scores[m]):.3f})")
    ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls=":")
    ax.axvline(TARGET_FPR, color=INK_2, lw=1, ls="--")
    ax.text(TARGET_FPR + 0.01, 0.03, "FPR = %5", color=INK_2, fontsize=9)
    _style(ax, title, "Yanlış pozitif oranı (FPR)", "Doğru pozitif oranı (TPR)")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


def plot_detection_limit(det: pd.DataFrame, models: list[str], title: str):
    types = [t for t in ["intercept_resend", "breidbart", "biased_intercept_resend"] if t in set(det.attack_type)]
    names = {"intercept_resend": "Z/X intercept-resend", "breidbart": "Breidbart",
             "biased_intercept_resend": "Taraflı intercept-resend"}
    fig, axes = plt.subplots(1, len(types), figsize=(5.2 * len(types), 4.2), sharey=True, squeeze=False)
    palette = [GRAY, C1, C3, C2, C4, INK_2]
    for ax, t in zip(axes[0], types):
        for m, col in zip(models, palette):
            g = det[(det.model == m) & (det.attack_type == t)].sort_values("rate")
            ax.plot(g.rate, g.tpr, color=col, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=m)
        ax.axhline(0.9, color=INK_2, lw=1, ls=":")
        ax.set_xscale("log")
        rates = sorted(det[det.attack_type == t].rate.unique())
        ax.set_xticks(rates, [f"{r:g}" for r in rates])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylim(-0.03, 1.03)
        _style(ax, names[t], "Saldırı oranı (r)", "Tespit oranı (FPR = %5'te TPR)" if t == types[0] else "")
    axes[0][0].text(axes[0][0].get_xlim()[0] * 1.05, 0.92, "%90", color=INK_2, fontsize=9)
    axes[0][-1].legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    return fig


def plot_confusions(scores: pd.DataFrame, summary: pd.DataFrame, models: list[str], title: str):
    thr = dict(zip(summary.model, summary.thr_fpr5))
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.4))
    y = scores.label_attack.to_numpy()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#9dc8f7", "#2370cd"])
    for ax, m in zip(np.atleast_1d(axes), models):
        cm = confusion_matrix(y, (scores[m] > thr[m]).astype(int))
        ax.imshow(cm, cmap=cmap, vmin=0, vmax=cm.max())
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v}\n({v / cm[i].sum():.0%})", ha="center", va="center", fontsize=9,
                    color="white" if v > cm.max() * 0.6 else INK)
        ax.set_xticks([0, 1], ["temiz", "saldırı"]); ax.set_yticks([0, 1], ["temiz", "saldırı"])
        ax.set_xlabel("Tahmin", color=INK_2); ax.set_ylabel("Gerçek", color=INK_2)
        ax.set_title(m, fontsize=10, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    return fig


def multiclass_attack_type(train, test, feats=FEATURES_V2):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    m.fit(train[feats].fillna(0), train.label_attack_type)
    pred = m.predict(test[feats].fillna(0))
    labels = ["none", "intercept_resend", "breidbart", "biased_intercept_resend"]
    labels = [l for l in labels if l in set(test.label_attack_type)]
    cm = pd.DataFrame(confusion_matrix(test.label_attack_type, pred, labels=labels), index=labels, columns=labels)
    return cm, balanced_accuracy_score(test.label_attack_type, pred)


def plot_multiclass(cm: pd.DataFrame, bal_acc: float):
    names = {"none": "temiz", "intercept_resend": "Z/X I-R", "breidbart": "Breidbart",
             "biased_intercept_resend": "taraflı I-R"}
    norm = cm.div(cm.sum(1), axis=0)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    from matplotlib.colors import LinearSegmentedColormap
    ax.imshow(norm.values, cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", "#9dc8f7", "#2370cd"]), vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(norm.values):
        ax.text(j, i, f"{v:.0%}\n({cm.values[i, j]})", ha="center", va="center", fontsize=9,
                color="white" if v > 0.6 else INK)
    lab = [names[c] for c in cm.columns]
    ax.set_xticks(range(len(lab)), lab); ax.set_yticks(range(len(lab)), lab)
    ax.set_xlabel("Tahmin", color=INK_2); ax.set_ylabel("Gerçek", color=INK_2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Saldırı türü sınıflandırması (Gradient Boosting, v2)\ndengeli doğruluk {bal_acc:.2f} · şans düzeyi "
                 f"{1 / len(lab):.2f}", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def leak_regression(train, test, feats=FEATURES_V2):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tr, te = train[train.label_attack == 1], test[test.label_attack == 1]
    out, preds = {}, {}
    for name, m in {"Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
                    "Gradient Boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0),
                    "Sadece QBER (doğrusal)": None}.items():
        if m is None:
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
            f = ["qber"]
        else:
            f = feats
        m.fit(tr[f].fillna(0), tr.info_eve_known_frac)
        p = m.predict(te[f].fillna(0))
        preds[name] = p
        out[name] = {"r2": r2_score(te.info_eve_known_frac, p), "mae": mean_absolute_error(te.info_eve_known_frac, p)}
    return pd.DataFrame(out).T, te, preds


def plot_leak(te: pd.DataFrame, pred: np.ndarray, name: str, r2: float, mae: float):
    fig, ax = plt.subplots(figsize=(6, 5))
    cols = {"intercept_resend": C1, "breidbart": C2, "biased_intercept_resend": C3}
    labs = {"intercept_resend": "Z/X I-R", "breidbart": "Breidbart", "biased_intercept_resend": "taraflı I-R"}
    for t, g in te.groupby("label_attack_type"):
        ax.scatter(g.info_eve_known_frac, pred[te.label_attack_type.to_numpy() == t], s=26, color=cols.get(t, INK_2),
                   edgecolor="white", linewidth=0.8, alpha=0.9, label=labs.get(t, t))
    lim = [0, max(te.info_eve_known_frac.max(), pred.max()) * 1.05]
    ax.plot(lim, lim, color=INK_2, lw=1, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.text(0.03, 0.95, f"{name}\nR² = {r2:.2f} · MAE = {mae:.3f}", transform=ax.transAxes, va="top", color=INK, fontsize=10)
    _style(ax, "Eve'in bildiği anahtar oranı: gerçek vs tahmin", "Gerçek (elenmiş anahtarın doğru bilinen kısmı)",
           "Tahmin")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig
