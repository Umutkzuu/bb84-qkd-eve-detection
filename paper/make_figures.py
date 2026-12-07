import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"

C1, C2, C3, C4, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c", "#191919", "#666666"
COL_W = 3.45

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 7.5, "axes.titlesize": 8,
    "axes.labelsize": 7.5, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.4,
    "lines.markersize": 4, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

def dec(L, v, spec="g"):
    s = format(v, spec)
    return s.replace(".", ",") if L == "tr" else s


def localize(ax, L, axes="y"):
    if L != "tr":
        return
    f = matplotlib.ticker.FuncFormatter(lambda v, p: format(round(v, 6), "g").replace(".", ","))
    if "y" in axes:
        ax.yaxis.set_major_formatter(f)
    if "x" in axes:
        ax.xaxis.set_major_formatter(f)


T = {
    "en": {
        "n_qubits": "Qubits sent per session", "auc": "ROC-AUC",
        "fs": {"Sadece QBER": "QBER only", "v2 özellikleri": "Session features (v2)",
               "Oracle (kanal biliniyor)": "Oracle (channel known)"},
        "session": "Session index", "qber": "QBER", "baseline": "Baseline (accepted past sessions)",
        "obs": "Session QBER", "eve_on": "Eve active", "cusum": "CUSUM", "threshold": "threshold $h=8$",
        "first_alarm": "first alarm (delay {d})",
        "models": {"QBER eşiği": "QBER threshold", "LogReg (v2, bağlamsız)": "LogReg (no context)",
                   "LogReg (v2 + bağlam)": "LogReg (with context)", "Random Forest (v2 + bağlam)": "RF (with context)",
                   "QSVC (seçilmiş 4, 4 qubit)": "QSVC (4 qubits)", "CUSUM (etiketsiz)": "CUSUM (unsupervised)"},
        "auc_ci": "ROC-AUC (test set, 95% bootstrap CI)",
        "rate": "Attack rate $r$", "tpr": "Detection rate at FPR = 5%",
        "types": {"intercept_resend": "Z/X intercept-resend", "breidbart": "Breidbart"},
        "shots": "Shots per kernel entry", "exact": "exact",
        "bw": "bandwidth {b:g}", "bw_tuned": "bandwidth {b:g} (tuned noiseless)", "classical": "classical LogReg (PCA-4)",
    },
    "tr": {
        "n_qubits": "Oturum başına gönderilen kubit", "auc": "ROC-AUC",
        "fs": {"Sadece QBER": "Yalnızca QBER", "v2 özellikleri": "Oturum özellikleri (v2)",
               "Oracle (kanal biliniyor)": "Oracle (kanal biliniyor)"},
        "session": "Oturum sırası", "qber": "QBER", "baseline": "Taban çizgisi (kabul edilen geçmiş oturumlar)",
        "obs": "Oturum QBER değeri", "eve_on": "Eve etkin", "cusum": "CUSUM", "threshold": "eşik $h=8$",
        "first_alarm": "ilk alarm (gecikme {d})",
        "models": {"QBER eşiği": "QBER eşiği", "LogReg (v2, bağlamsız)": "LogReg (bağlamsız)",
                   "LogReg (v2 + bağlam)": "LogReg (bağlamlı)", "Random Forest (v2 + bağlam)": "RF (bağlamlı)",
                   "QSVC (seçilmiş 4, 4 qubit)": "QSVC (4 kubit)", "CUSUM (etiketsiz)": "CUSUM (etiketsiz)"},
        "auc_ci": "ROC-AUC (test seti, %95 bootstrap GA)",
        "rate": "Saldırı oranı $r$", "tpr": "FPR = %5'te tespit oranı",
        "types": {"intercept_resend": "Z/X intercept-resend", "breidbart": "Breidbart"},
        "shots": "Kernel girdisi başına ölçüm", "exact": "tam",
        "bw": "bant genişliği {b:g}", "bw_tuned": "bant genişliği {b:g} (gürültüsüz ayar)", "classical": "klasik LogReg (PCA-4)",
    },
}


def fig_block_size(L):
    t = T[L]
    d = pd.read_csv(R / "phase3_block_size_eval.csv")
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    for (name, g), col in zip(d.groupby("feature_set", sort=False), (C1, C2, C3)):
        ax.errorbar(g.n_qubits, g.roc_auc, yerr=g["std"], color=col, marker="o", mec="white", mew=0.8, capsize=2,
                    elinewidth=0.8, label=t["fs"][name])
    ax.set_xscale("log", base=2)
    ns = sorted(d.n_qubits.unique())
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel(t["n_qubits"]); ax.set_ylabel(t["auc"]); ax.set_ylim(0.55, 1.02)
    ax.legend(frameon=False, loc="lower right")
    localize(ax, L)
    return fig


def fig_stream(L):
    t = T[L]
    g = pd.read_csv(R / "paper_stream_example.csv").sort_values("t")
    start = int(g.attack_start.iloc[0])
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 2.9), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    ax = axes[0]
    ax.plot(g.t, g.qber - g.ctx_qber_delta, color=INK2, ls="--", label=t["baseline"])
    ax.plot(g.t, g.qber, "o", color=C1, mec="white", mew=0.6, ms=3.5, label=t["obs"])
    for a in axes:
        a.axvspan(start - 0.5, g.t.max() + 0.5, color=C2, alpha=0.09, lw=0)
        a.axvline(start - 0.5, color=C2, lw=1)
    ax.text(g.t.max(), g.qber.min(), t["eve_on"], fontsize=6.5, va="bottom", ha="right", color=INK)
    ax.set_ylabel(t["qber"]); ax.legend(frameon=False, loc="upper left")
    ax = axes[1]
    ax.plot(g.t, g.ctx_cusum, color=C2)
    ax.axhline(8, color=INK, lw=0.8, ls=":")
    ax.text(0, 9.5, t["threshold"], fontsize=6.5, color=INK2)
    al = g[g.ctx_cusum > 8]
    if len(al):
        t0 = int(al.t.iloc[0])
        ax.plot([t0], [al.ctx_cusum.iloc[0]], "o", color=INK, ms=4)
        ax.annotate(t["first_alarm"].format(d=t0 - start), (t0, al.ctx_cusum.iloc[0]), xytext=(-62, 8),
                    textcoords="offset points", fontsize=6.5)
    ax.set_ylabel(t["cusum"]); ax.set_xlabel(t["session"])
    localize(axes[0], L)
    fig.align_ylabels(axes)
    return fig


def fig_final_auc(L):
    t = T[L]
    d = pd.read_csv(R / "phase5_final_streams.csv").merge(pd.read_csv(R / "phase5_ci_streams.csv"), on="model")
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    y = np.arange(len(d))[::-1]
    cols = [C2 if m.startswith("QSVC") else (GRAY if m.startswith(("QBER", "CUSUM")) else C1) for m in d.model]
    ax.barh(y, d.roc_auc, color=cols, height=0.6)
    ax.errorbar(d.roc_auc, y, xerr=[d.roc_auc - d.auc_ci_low, d.auc_ci_high - d.roc_auc], fmt="none", ecolor=INK2,
                lw=0.8, capsize=2)
    for yi, a, hi in zip(y, d.roc_auc, d.auc_ci_high):
        ax.text(hi + 0.006, yi, dec(L, a, ".3f"), va="center", fontsize=6.5)
    ax.set_yticks(y, [t["models"][m] for m in d.model])
    ax.set_xlim(0.5, 1.0); ax.set_xlabel(t["auc_ci"]); ax.grid(axis="y", visible=False)
    localize(ax, L, "x")
    return fig


def fig_detection(L):
    t = T[L]
    d = pd.read_csv(R / "phase5_detection_streams.csv")
    models = ["QBER eşiği", "LogReg (v2, bağlamsız)", "LogReg (v2 + bağlam)", "QSVC (seçilmiş 4, 4 qubit)", "CUSUM (etiketsiz)"]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.1), sharey=True)
    for ax, typ in zip(axes, ["intercept_resend", "breidbart"]):
        for m, col in zip(models, (GRAY, C1, C3, C2, C4)):
            g = d[(d.model == m) & (d.attack_type == typ)].sort_values("rate")
            ax.plot(g.rate, g.tpr, color=col, marker="o", mec="white", mew=0.6, label=t["models"][m])
        ax.set_xscale("log"); ax.set_xticks([0.05, 0.1, 0.2], [dec(L, v) for v in (0.05, 0.1, 0.2)])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(t["types"][typ]); ax.set_xlabel(t["rate"]); ax.set_ylim(-0.03, 1.03)
    axes[0].set_ylabel(t["tpr"])
    localize(axes[0], L)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3)
    return fig


def fig_noise(L):
    t = T[L]
    a = pd.read_csv(R / "phase4_noise.csv").assign(bandwidth=0.01)
    b = pd.read_csv(R / "phase4_noise_bandwidth.csv")
    d = pd.concat([a, b])
    d = d[np.isclose(d.depol, 0)]
    order = [0, 4096, 1024, 256, 64]
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    for bw, col in zip([0.01, 0.1, 0.25, 0.5], (C2, C1, C3, C4)):
        g = d[d.bandwidth == bw].set_index("shots")
        g = g.reindex([o for o in order if o in g.index])
        lab = (t["bw_tuned"] if bw == 0.01 else t["bw"]).format(b=bw)
        lab = lab.replace(f"{bw:g}", dec(L, bw))
        ax.plot([order.index(o) for o in g.index], g.roc_auc, color=col, marker="o", mec="white", mew=0.6, label=lab)
    ax.axhline(0.838, color=INK, lw=0.8, ls=":")
    ax.text(4, 0.843, t["classical"], fontsize=6.5, ha="right", color=INK2)
    ax.set_xticks(range(len(order)), [t["exact"]] + [str(o) for o in order[1:]])
    ax.set_xlabel(t["shots"]); ax.set_ylabel(t["auc"]); ax.set_ylim(0.65, 0.87)
    ax.legend(frameon=False, loc="lower left")
    localize(ax, L)
    return fig


if __name__ == "__main__":
    langs = sys.argv[1:] or ["en", "tr"]
    OUT.mkdir(parents=True, exist_ok=True)
    for L in langs:
        for name, fn in [("block_size", fig_block_size), ("stream_example", fig_stream), ("final_auc", fig_final_auc),
                         ("detection", fig_detection), ("qsvc_noise", fig_noise)]:
            fig = fn(L)
            fig.savefig(OUT / f"{name}_{L}.pdf")
            fig.savefig(OUT / f"{name}_{L}.png", dpi=200)
            plt.close(fig)
            print(OUT / f"{name}_{L}.pdf")
