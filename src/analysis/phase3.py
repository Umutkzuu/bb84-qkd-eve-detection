from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from detection.classical import MODEL_NAMES, get_models
from detection.evaluate import cross_validate, importance
from detection.features import (FEATURE_SETS, FEATURES_ORACLE, FEATURES_QBER, FEATURES_STREAM, FEATURES_V2,
                                extract_features, make_labels)
from qkd import ChannelSampler, make_attack, run_bb84

from .phase1 import GRID, INK, INK_2, _style

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
NEUTRAL = "#c9c9c9"

STREAM_SETS = {
    "QBER": FEATURES_QBER,
    "v2": FEATURES_V2,
    "Bağlam": FEATURES_STREAM,
    "v2 + bağlam": FEATURES_V2 + FEATURES_STREAM,
}


def compare_feature_sets(sessions: pd.DataFrame, streams: pd.DataFrame, models=None) -> pd.DataFrame:
    models = models or get_models()
    rows = []
    for name, feats in FEATURE_SETS.items():
        cv = cross_validate(sessions, feats, models)
        rows.append(cv.assign(dataset="Bağımsız oturumlar", feature_set=name))
    for name, feats in STREAM_SETS.items():
        cv = cross_validate(streams, feats, models, groups="stream_id")
        rows.append(cv.assign(dataset="Oturum akışları", feature_set=name))
    return pd.concat(rows, ignore_index=True)


def plot_feature_sets(cv: pd.DataFrame, model: str = "logreg", metric: str = "roc_auc"):
    d = cv[cv.model == model].groupby(["dataset", "feature_set"], sort=False)[metric].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(d))[::-1]
    best = d["mean"].idxmax()
    colors = [C1 if i == best else "#84b9f3" for i in d.index]
    ax.barh(y, d["mean"], xerr=d["std"], color=colors, height=0.62, error_kw=dict(ecolor=INK_2, lw=1, capsize=3))
    ax.set_yticks(y, [f"{fs}" for fs in d.feature_set])
    for yi, (m, s) in zip(y, zip(d["mean"], d["std"])):
        ax.text(m + s + 0.005, yi, f"{m:.3f}", va="center", color=INK, fontsize=9)
    n1 = (d.dataset == "Bağımsız oturumlar").sum()
    sep = y[n1 - 1] - 0.5
    ax.axhline(sep, color=INK_2, lw=0.8, ls=":")
    ax.text(0.995, y[0], "Bağımsız oturumlar\n(5-fold)", color=INK_2, fontsize=9, va="center", ha="right")
    ax.text(0.995, y[n1], "Oturum akışları\n(akışa göre gruplu 5-fold)", color=INK_2, fontsize=9, va="center", ha="right")
    ax.set_xlim(0.5, 1.0)
    _style(ax, f"Hangi bilgi Eve'i ele veriyor? ({MODEL_NAMES[model]}, ROC-AUC)", "ROC-AUC (ort. ± std, katlar)", "")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_importance(imp: pd.DataFrame, top: int = 12, title=""):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    colors = [C2 if f.startswith("ctx_") else C1 for f in d.feature]
    ax.barh(d.feature, d.importance, xerr=d["std"], color=colors, height=0.62,
            error_kw=dict(ecolor=INK_2, lw=1, capsize=2))
    from matplotlib.patches import Patch
    handles = [Patch(color=C1, label="Oturum içi")]
    if any(f.startswith("ctx_") for f in d.feature):
        handles.insert(0, Patch(color=C2, label="Bağlam (geçmiş oturumlar)"))
    ax.legend(handles=handles, frameon=False, loc="lower right")
    _style(ax, title or "Permutation importance (ROC-AUC düşüşü)", "ROC-AUC düşüşü", "")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def experiment_block_size(ns=(256, 512, 1024, 2048, 4096), sessions=300, seed=40,
                          sampler: ChannelSampler | None = None):
    sampler = sampler or ChannelSampler(depolarizing=(0.0, 0.06), amp_damping=(0.0, 0.06), readout=(0.0, 0.02))
    rng = np.random.default_rng(seed)
    attacks = [{"name": "intercept_resend", "rate": 0.05}, {"name": "intercept_resend", "rate": 0.1},
               {"name": "breidbart", "rate": 0.05}, {"name": "breidbart", "rate": 0.1}]
    rows = []
    for n in ns:
        for i in range(sessions):
            cfg = dict(attacks[rng.integers(len(attacks))]) if i % 2 else {"name": "none"}
            atk = make_attack(cfg.pop("name"), **cfg)
            s = int(rng.integers(0, 2**31))
            res = run_bb84(n, atk, channel=sampler.sample(rng), seed=s)
            rows.append({**extract_features(res, 0.5, seed=s), **make_labels(res)})
    return pd.DataFrame(rows)


def evaluate_block_size(df: pd.DataFrame) -> pd.DataFrame:
    from detection.classical import get_models
    m = {"logreg": get_models()["logreg"]}
    rows = []
    for n, g in df.groupby("n_qubits"):
        for name, feats in {"Sadece QBER": FEATURES_QBER, "v2 özellikleri": FEATURES_V2,
                            "Oracle (kanal biliniyor)": FEATURES_ORACLE}.items():
            cv = cross_validate(g.reset_index(drop=True), feats, m)
            rows.append({"n_qubits": n, "feature_set": name, "roc_auc": cv.roc_auc.mean(), "std": cv.roc_auc.std(),
                         "bal_acc": cv.bal_acc.mean()})
    return pd.DataFrame(rows)


def plot_block_size(res: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for (name, g), col in zip(res.groupby("feature_set", sort=False), (C1, C2, C3)):
        ax.errorbar(g.n_qubits, g.roc_auc, yerr=g["std"], color=col, lw=2, marker="o", ms=8, mec="white", mew=1.5,
                    capsize=3, label=name)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(res.n_qubits.unique()), [str(n) for n in sorted(res.n_qubits.unique())])
    ax.axhline(0.5, color=INK_2, lw=1, ls=":")
    ax.text(res.n_qubits.min(), 0.51, "rastgele tahmin", color=INK_2, fontsize=9)
    _style(ax, "Blok büyüdükçe istatistiksel gürültü azalır (temiz vs r ≤ 0.1)", "Oturum başına gönderilen qubit",
           "ROC-AUC (Lojistik Regresyon)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


def pick_example_stream(streams: pd.DataFrame, rate=0.1):
    cand = streams[(streams.attack_start >= 0) & (streams.label_attack_rate == rate)].stream_id.unique()
    if len(cand) == 0:
        cand = streams[streams.attack_start >= 0].stream_id.unique()
    return int(cand[0])


def plot_stream_example(streams: pd.DataFrame, stream_id: int, h: float = 5.0):
    g = streams[streams.stream_id == stream_id].sort_values("t")
    start = int(g.attack_start.iloc[0])
    atk = g[g.label_attack == 1]
    title_atk = f"{atk.label_attack_type.iloc[0]}, r = {atk.label_attack_rate.iloc[0]}" if len(atk) else "saldırı yok"
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})

    ax = axes[0]
    base = g.qber - g.ctx_qber_delta
    ax.plot(g.t, base, color=INK_2, lw=2, ls="--", label="Taban çizgisi (kabul edilmiş geçmiş oturumlar)")
    ax.plot(g.t, g.qber, "o", ms=6, color=C1, mec="white", mew=1, label="Oturum QBER'i")
    if start >= 0:
        ax.axvspan(start - 0.5, g.t.max() + 0.5, color=C2, alpha=0.08)
        ax.axvline(start - 0.5, color=C2, lw=1.5)
        ax.text(start, ax.get_ylim()[1] if False else g.qber.max() * 1.02, " Eve devrede", color=INK, fontsize=9, va="bottom")
    _style(ax, f"Akış #{stream_id}: kanal yavaşça sürükleniyor, Eve aniden geliyor ({title_atk})", "", "QBER")
    ax.legend(frameon=False, loc="upper left", fontsize=9)

    ax = axes[1]
    ax.plot(g.t, g.ctx_cusum, color=C2, lw=2, label="CUSUM (birikmiş kanıt)")
    ax.axhline(h, color=INK, lw=1, ls=":")
    ax.text(0, h * 1.05, f"alarm eşiği h = {h:g}", color=INK_2, fontsize=9, va="bottom")
    alarm = g[g.ctx_cusum > h]
    if len(alarm):
        t0 = int(alarm.t.iloc[0])
        ax.plot([t0], [alarm.ctx_cusum.iloc[0]], "o", ms=9, color=INK, mec="white", mew=1.5)
        lab = f"ilk alarm: oturum {t0}" + (f" (gecikme {t0 - start})" if start >= 0 and t0 >= start else "")
        ax.annotate(lab, (t0, alarm.ctx_cusum.iloc[0]), xytext=(10, 0), textcoords="offset points", fontsize=9,
                    color=INK, va="center")
    if start >= 0:
        ax.axvspan(start - 0.5, g.t.max() + 0.5, color=C2, alpha=0.08)
        ax.axvline(start - 0.5, color=C2, lw=1.5)
    _style(ax, "", "Oturum (t)", "CUSUM")
    fig.tight_layout()
    return fig


def cusum_alarm_table(streams: pd.DataFrame, hs=(2, 3, 4, 5, 6, 8, 10, 12, 15)) -> pd.DataFrame:
    rows = []
    for h in hs:
        fa, delays = [], {}
        for sid, g in streams.groupby("stream_id"):
            g = g.sort_values("t")
            start = int(g.attack_start.iloc[0])
            alarms = g[g.ctx_cusum > h].t.to_numpy()
            pre = alarms[alarms < start] if start >= 0 else alarms
            fa.append(len(pre) > 0)
            if start >= 0 and len(pre) == 0:
                post = alarms[alarms >= start]
                r = float(g.label_attack_rate.max())
                delays.setdefault(r, []).append((post[0] - start) if len(post) else np.nan)
        row = {"h": h, "false_alarm_rate": float(np.mean(fa))}
        for r, d in sorted(delays.items()):
            d = np.array(d, float)
            row[f"detected_r{r:g}"] = float(np.mean(~np.isnan(d)))
            row[f"median_delay_r{r:g}"] = float(np.nanmedian(d)) if np.any(~np.isnan(d)) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def plot_cusum_tradeoff(tab: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(tab.h, tab.false_alarm_rate, color=INK_2, lw=2, marker="o", ms=7, mec="white", mew=1.5)
    _style(ax, "Yanlış alarm: Eve gelmeden alarm veren akış oranı", "CUSUM alarm eşiği (h)", "Yanlış alarm oranı")
    ax.set_ylim(-0.03, 1.03)

    ax = axes[1]
    rates = sorted({c.split("_r")[1] for c in tab.columns if c.startswith("median_delay")}, key=float)
    for r, col in zip(rates, (C1, C2, C3)):
        ax.plot(tab.h, tab[f"median_delay_r{r}"], color=col, lw=2, marker="o", ms=7, mec="white", mew=1.5,
                label=f"Eve r = {r}")
    _style(ax, "Tespit gecikmesi (ortanca, oturum)", "CUSUM alarm eşiği (h)", "Eve başladıktan sonra geçen oturum")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


def save_all(root: Path, sessions: pd.DataFrame, streams: pd.DataFrame, block: pd.DataFrame | None = None, h=5.0):
    figs_dir = root / "results/figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    out = {}

    cv = compare_feature_sets(sessions, streams)
    cv.to_csv(root / "results/phase3_cv.csv", index=False)
    out["feature_sets"] = plot_feature_sets(cv)

    imp = importance(streams, FEATURES_V2 + FEATURES_STREAM, get_models()["random_forest"], groups="stream_id",
                     n_repeats=5)
    imp.to_csv(root / "results/phase3_importance_streams.csv", index=False)
    out["importance_streams"] = plot_importance(imp, title="Akışlarda en önemli özellikler (Random Forest)")

    imp_s = importance(sessions, FEATURES_V2, get_models()["random_forest"], n_repeats=5)
    imp_s.to_csv(root / "results/phase3_importance_sessions.csv", index=False)
    out["importance_sessions"] = plot_importance(imp_s, title="Bağımsız oturumlarda en önemli özellikler (Random Forest)")

    sid = pick_example_stream(streams)
    out["stream_example"] = plot_stream_example(streams, sid, h=h)

    tab = cusum_alarm_table(streams)
    tab.to_csv(root / "results/phase3_cusum.csv", index=False)
    out["cusum_tradeoff"] = plot_cusum_tradeoff(tab)

    if block is not None:
        res = evaluate_block_size(block)
        res.to_csv(root / "results/phase3_block_size_eval.csv", index=False)
        out["block_size"] = plot_block_size(res)

    paths = {}
    for name, fig in out.items():
        p = figs_dir / f"phase3_{name}.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths[name] = p
    return paths, cv
