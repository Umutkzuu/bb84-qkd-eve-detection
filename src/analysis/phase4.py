from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold

from detection.evaluate import cross_validate
from detection.features import FEATURES_STREAM, FEATURES_V2
from detection.quantum import (AnglePreprocessor, QuantumKernelSVC, Subsampled, VQCClassifier, pca_logreg,
                               pca_rbf_svm, select_logreg)

from .phase1 import INK, INK_2, _style

C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
D = 4


QSVC_GRID = {"bandwidth": [0.05, 0.1, 0.25, 0.5, 1.0], "C": [0.1, 1.0, 10.0]}
RBF_GRID = {"svc__gamma": [0.01, 0.03, 0.1, 0.3, 1.0], "svc__C": [0.1, 1.0, 10.0]}


def tune(df: pd.DataFrame, features: list[str], groups: str | None = None, seed: int = 0) -> dict:
    X, y = df[features].fillna(0), df["label_attack"].to_numpy()
    if groups:
        cv = list(StratifiedGroupKFold(4, shuffle=True, random_state=seed).split(X, y, df[groups]))
    else:
        cv = list(StratifiedKFold(4, shuffle=True, random_state=seed).split(X, y))
    out = {}
    for name, est, grid in [("qsvc", QuantumKernelSVC(n_components=D), QSVC_GRID),
                            ("rbf_svm", pca_rbf_svm(D), RBF_GRID)]:
        gs = GridSearchCV(est, grid, scoring="roc_auc", cv=cv, n_jobs=1).fit(X, y)
        res = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score"]]
        out[name] = {"best_params": gs.best_params_, "best_auc": float(gs.best_score_), "table": res}
    return out


VQC_BANDWIDTH = 0.25


def tuned_models(tuning: dict, include_vqc=True, vqc_maxiter=100, max_train=300,
                 vqc_bandwidth: float = VQC_BANDWIDTH) -> dict:
    qp = tuning["qsvc"]["best_params"]
    rp = tuning["rbf_svm"]["best_params"]
    q = QuantumKernelSVC(n_components=D, **qp)
    r = pca_rbf_svm(D).set_params(**rp)
    m = {
        "LogReg (tüm özellikler)": __import__("detection.classical", fromlist=["get_models"]).get_models()["logreg"],
        "LogReg (PCA-4)": pca_logreg(D),
        "RBF-SVM (PCA-4)": r,
        "QSVC (4 qubit)": q,
    }
    if include_vqc:
        m[f"VQC (4 qubit, n={max_train})"] = VQCClassifier(n_components=D, maxiter=vqc_maxiter, max_train=max_train,
                                                         bandwidth=vqc_bandwidth)
        m[f"QSVC (4 qubit, n={max_train})"] = Subsampled(q, max_train)
        m[f"LogReg (PCA-4, n={max_train})"] = Subsampled(pca_logreg(D), max_train)
    return m


def compare(sessions, streams, tune_s, tune_st, include_vqc=True, vqc_maxiter=100):
    rows = []
    cv = cross_validate(sessions, FEATURES_V2, tuned_models(tune_s, include_vqc, vqc_maxiter))
    rows.append(cv.assign(dataset="Bağımsız oturumlar (v2)"))
    cv = cross_validate(streams, FEATURES_V2 + FEATURES_STREAM, tuned_models(tune_st, include_vqc, vqc_maxiter),
                        groups="stream_id")
    rows.append(cv.assign(dataset="Oturum akışları (v2 + bağlam)"))
    return pd.concat(rows, ignore_index=True)


def _model_color(name):
    if name.startswith("QSVC") or name.startswith("VQC"):
        return C2
    return C1


def plot_comparison(cv: pd.DataFrame):
    datasets = list(dict.fromkeys(cv.dataset))
    fig, axes = plt.subplots(len(datasets), 1, figsize=(8.5, 3.0 * len(datasets) + 0.8), sharex=True)
    for ax, ds in zip(np.atleast_1d(axes), datasets):
        d = cv[cv.dataset == ds].groupby("model", sort=False).roc_auc.agg(["mean", "std"])
        y = np.arange(len(d))[::-1]
        ax.barh(y, d["mean"], xerr=d["std"], color=[_model_color(n) for n in d.index], height=0.62,
                error_kw=dict(ecolor=INK_2, lw=1, capsize=3))
        ax.set_yticks(y, d.index)
        for yi, (m, s) in zip(y, zip(d["mean"], d["std"])):
            ax.text(m + s + 0.006, yi, f"{m:.3f}", va="center", color=INK, fontsize=9)
        ax.set_xlim(0.5, 1.0)
        _style(ax, ds, "ROC-AUC (ort. ± std, 5 kat)" if ds == datasets[-1] else "", "")
        ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=C1, label="Klasik"), Patch(color=C2, label="Kuantum (statevector simülasyonu)")],
               frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def select_top_features(tune_df: pd.DataFrame, features: list[str], k: int = D, groups="stream_id") -> list[str]:
    from detection.classical import get_models
    from detection.evaluate import importance
    imp = importance(tune_df, features, get_models()["random_forest"], k=4, groups=groups, n_repeats=5)
    return imp.feature.head(k).tolist(), imp


def compare_selected(streams, streams_tune, include_vqc=True, vqc_maxiter=100, max_train=300):
    feats = FEATURES_V2 + FEATURES_STREAM
    cols, imp = select_top_features(streams_tune, feats)
    X, y = streams_tune[feats].fillna(0), streams_tune.label_attack.to_numpy()
    cv_in = list(StratifiedGroupKFold(4, shuffle=True, random_state=0).split(X, y, streams_tune.stream_id))
    gs = GridSearchCV(QuantumKernelSVC(columns=tuple(cols)), {"bandwidth": [0.05, 0.1, 0.25, 0.5], "C": [1.0, 10.0, 100.0]},
                      scoring="roc_auc", cv=cv_in).fit(X, y)
    q = QuantumKernelSVC(columns=tuple(cols), **gs.best_params_)
    models = {
        "LogReg (tüm özellikler)": __import__("detection.classical", fromlist=["get_models"]).get_models()["logreg"],
        "LogReg (seçilmiş 4)": select_logreg(cols),
        "QSVC (seçilmiş 4 → 4 qubit)": q,
    }
    if include_vqc:
        models[f"VQC (seçilmiş 4, n={max_train})"] = VQCClassifier(columns=tuple(cols), maxiter=vqc_maxiter,
                                                                  max_train=max_train, bandwidth=VQC_BANDWIDTH)
        models[f"LogReg (seçilmiş 4, n={max_train})"] = Subsampled(select_logreg(cols), max_train)
    cv = cross_validate(streams, feats, models, groups="stream_id")
    return cv.assign(dataset="Oturum akışları: seçilmiş 4 özellik"), {"columns": cols, "qsvc_params": gs.best_params_,
                                                                     "qsvc_tune_auc": float(gs.best_score_)}


def kernel_concentration(X_angles: np.ndarray, d: int, reps: int, entanglement="linear", n=200, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_angles), min(n, len(X_angles)), replace=False)
    q = QuantumKernelSVC(n_components=d, reps=reps, entanglement=entanglement)
    k = q._kernel_obj()
    K = k.evaluate(X_angles[idx])
    off = K[~np.eye(len(K), dtype=bool)]
    return {"k_mean": float(off.mean()), "k_var": float(off.var())}


def ablation(df: pd.DataFrame, features=FEATURES_V2, ds=(2, 4, 6, 8), reps_list=(1, 2, 3),
             bandwidths=(0.05, 0.1, 0.25, 0.5, 1.0), k=5):
    rows = []
    X = df[features].fillna(0).to_numpy()
    for d, reps, bw in itertools.product(ds, reps_list, bandwidths):
        if reps != 2 and d != 4:
            continue
        cv = cross_validate(df, features, {"q": QuantumKernelSVC(n_components=d, reps=reps, bandwidth=bw)}, k=k)
        ang = AnglePreprocessor(d, bw).fit_transform(X)
        rows.append({"d": d, "reps": reps, "bandwidth": bw, "roc_auc": cv.roc_auc.mean(), "std": cv.roc_auc.std(),
                     **kernel_concentration(ang, d, reps)})
    return pd.DataFrame(rows)


def plot_ablation(ab: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    cols = {2: C1, 4: C2, 6: C3, 8: C4}
    ax = axes[0]
    for d, g in ab[ab.reps == 2].groupby("d"):
        ax.plot(g.bandwidth, g.k_var, color=cols[d], lw=2, marker="o", ms=7, mec="white", mew=1.5, label=f"{d} qubit")
    ax.set_xscale("log"); ax.set_yscale("log")
    _style(ax, "Kernel konsantrasyonu: köşegen dışı k değerlerinin varyansı",
           "Bandwidth (açı ölçeği)\n← küçük açı: k ≈ 1, hepsi benzer      çok qubit + büyük açı: k ≈ 0, hepsi farklı →",
           "Var[k(x, x')]")
    ax.legend(frameon=False, loc="lower center", fontsize=9, ncol=2)

    ax = axes[1]
    for i, (d, g) in enumerate(ab[ab.reps == 2].groupby("d")):
        ax.errorbar(g.bandwidth * (1 + 0.06 * (i - 1.5)), g.roc_auc, yerr=g["std"], color=cols[d], lw=2, marker="o",
                    ms=7, mec="white", mew=1.5, capsize=3, elinewidth=1, label=f"{d} qubit")
    ax.set_xscale("log")
    _style(ax, "QSVC başarımı (bağımsız oturumlar, v2)", "Bandwidth (açı ölçeği)", "ROC-AUC")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    return fig


def noise_experiment(df: pd.DataFrame, qparams: dict, features=FEATURES_V2,
                     shots_list=(None, 4096, 1024, 256, 64), depols=(0.0, 0.001, 0.003, 0.01), k=5):
    rows = []
    for shots, p in itertools.product(shots_list, depols):
        q = QuantumKernelSVC(n_components=D, shots=shots, depol=p, **qparams)
        cv = cross_validate(df, features, {"q": q}, k=k)
        rows.append({"shots": shots or 0, "depol": p, "roc_auc": cv.roc_auc.mean(), "std": cv.roc_auc.std()})
    return pd.DataFrame(rows)


def noise_bandwidth_experiment(df: pd.DataFrame, features=FEATURES_V2,
                               configs=((0.1, 10.0), (0.25, 1.0), (0.5, 1.0)),
                               shots_list=(None, 1024, 256), depols=(0.0, 0.003), k=5):
    rows = []
    for (bw, C), shots, p in itertools.product(configs, shots_list, depols):
        cv = cross_validate(df, features, {"q": QuantumKernelSVC(bandwidth=bw, C=C, shots=shots, depol=p)}, k=k)
        rows.append({"bandwidth": bw, "C": C, "shots": shots or 0, "depol": p,
                     "roc_auc": cv.roc_auc.mean(), "std": cv.roc_auc.std()})
    return pd.DataFrame(rows)


def plot_noise(nz_tuned: pd.DataFrame, nz_bw: pd.DataFrame | None = None, classical_ref: float | None = None,
               tuned_bw: float = 0.01):
    d = nz_tuned.assign(bandwidth=tuned_bw)
    if nz_bw is not None:
        d = pd.concat([d, nz_bw], ignore_index=True)
    order = [0, 4096, 1024, 256, 64]
    xlab = {0: "tam\n(∞)", 4096: "4096", 1024: "1024", 256: "256", 64: "64"}
    depols = [0.0, 0.003]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    bws = sorted(d.bandwidth.unique())
    cols = dict(zip(bws, (C2, C1, C3, C4, INK_2)))
    for ax, p in zip(axes, depols):
        for bw in bws:
            g = d[(d.bandwidth == bw) & np.isclose(d.depol, p)]
            g = g.set_index("shots").reindex([o for o in order if o in set(g.shots)])
            xs = [order.index(o) for o in g.index]
            lab = f"bandwidth {bw:g}" + (" (ayar setinde seçilen)" if bw == tuned_bw else "")
            ax.plot(xs, g.roc_auc, color=cols[bw], lw=2, marker="o", ms=7, mec="white", mew=1.5, label=lab)
        if classical_ref:
            ax.axhline(classical_ref, color=INK, lw=1, ls=":")
            ax.text(len(order) - 1, classical_ref + 0.006, "klasik LogReg (PCA-4)", color=INK_2, fontsize=9, ha="right")
        ax.set_xticks(range(len(order)), [xlab[o] for o in order])
        _style(ax, "Kapı gürültüsü yok" if p == 0 else f"Kapı başına depolarizing p = {p:g} (yaklaşık model)",
               "Kernel girdisi başına shot", "ROC-AUC" if p == 0 else "")
        ax.set_ylim(0.5, 0.9)
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)
    fig.suptitle("NISQ gerçekçiliği: QSVC'nin shot ve kapı gürültüsüne dayanıklılığı", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    return fig


def vqc_training_curve(df, features=FEATURES_V2, bandwidth=VQC_BANDWIDTH, maxiter=150, seed=0):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    X, y = df[features].fillna(0), df.label_attack.to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    v = VQCClassifier(n_components=D, maxiter=maxiter, max_train=300, bandwidth=bandwidth, seed=seed).fit(Xtr, ytr)
    auc = roc_auc_score(yte, v.predict_proba(Xte)[:, 1])
    return np.array(v.loss_), auc


def plot_vqc_curve(losses: np.ndarray, auc: float):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(np.arange(1, len(losses) + 1), losses, color=C2, lw=2)
    ax.text(0.98, 0.9, f"Test ROC-AUC = {auc:.3f}", transform=ax.transAxes, ha="right", color=INK, fontsize=10)
    _style(ax, "VQC eğitimi (COBYLA, 300 örnek)", "Değerlendirme (fonksiyon çağrısı)", "Çapraz entropi kaybı")
    fig.tight_layout()
    return fig
