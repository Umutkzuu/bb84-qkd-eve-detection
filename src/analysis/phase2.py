from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qkd import (BiasedInterceptResend, Breidbart, Channel, ChannelSampler, InterceptResend, NoAttack,
                 eve_information, qber, qber_by_basis, run_bb84)
from qkd.theory import EVE_GUESS_ACC, qber_amp_damping, qber_theory

from .phase1 import INK, INK_2, _style

C1, C2, C3 = "#257de0", "#f47230", "#00b894"


def _seeds(seed, n):
    return np.random.default_rng(seed).integers(0, 2**31, n)


def experiment_breidbart(n_qubits=1500, reps=4, seed=10):
    rows = []
    rates = np.round(np.linspace(0, 1, 11), 2)
    seeds = iter(_seeds(seed, len(rates) * reps * 2))
    for r in rates:
        for cls in (InterceptResend, Breidbart):
            for _ in range(reps):
                atk = cls(rate=r) if r > 0 else NoAttack()
                res = run_bb84(n_qubits, atk, seed=int(next(seeds)))
                rows.append({"attack": cls.__name__, "rate": r, "qber": qber(res), **eve_information(res)})
    return pd.DataFrame(rows)


def plot_breidbart(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    names = {"InterceptResend": ("Z/X intercept-resend", C1), "Breidbart": ("Breidbart", C2)}
    x = np.linspace(0, 1, 100)

    ax = axes[0]
    ax.plot(x, qber_theory(x, 0), color=INK_2, lw=1.5, ls="--", label="Teori: r / 4 (ikisi için de)")
    for key, (lab, col) in names.items():
        g = df[df.attack == key].groupby("rate")["qber"].mean()
        ax.plot(g.index, g.values, "o", ms=8, color=col, mec="white", mew=1.5, label=lab)
    _style(ax, "Bıraktıkları iz aynı: QBER", "Saldırılan qubit oranı (r)", "QBER")
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    for key, (lab, col) in names.items():
        acc = EVE_GUESS_ACC["breidbart" if key == "Breidbart" else "intercept_resend"]
        ax.plot(x, acc * x, color=col, lw=1.5, ls="--", alpha=0.7)
        g = df[df.attack == key].groupby("rate")["eve_known_frac"].mean()
        ax.plot(g.index, g.values, "o", ms=8, color=col, mec="white", mew=1.5,
                label=f"{lab}  (teori {acc:.3f}·r)")
    _style(ax, "Çaldıkları bilgi farklı: Eve'in bildiği anahtar oranı", "Saldırılan qubit oranı (r)",
           "Elenmiş anahtarın doğru bilinen kısmı")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


def experiment_basis_asymmetry(n_qubits=1500, sessions=40, seed=20):
    groups = {
        "Sadece depolarizing (p=0.10)": (NoAttack(), Channel(depolarizing=0.10)),
        "Sadece amplitude damping (γ=0.12)": (NoAttack(), Channel(amp_damping=0.12)),
        "Taraflı Eve (r=0.25, %90 Z bazı), gürültüsüz": (BiasedInterceptResend(rate=0.25, p_x=0.1), Channel()),
    }
    rows = []
    seeds = iter(_seeds(seed, len(groups) * sessions))
    for name, (atk, ch) in groups.items():
        for _ in range(sessions):
            res = run_bb84(n_qubits, atk, channel=ch, seed=int(next(seeds)))
            rows.append({"group": name, "qber": qber(res), **qber_by_basis(res)})
    return pd.DataFrame(rows)


def plot_basis_asymmetry(df):
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    lim = max(df[["qber_z", "qber_x"]].max().max() * 1.1, 0.1)
    ax.plot([0, lim], [0, lim], color=INK_2, lw=1, ls="--")
    ax.text(lim * 0.97, lim * 0.93, "QBER_Z = QBER_X", color=INK_2, fontsize=9, ha="right", rotation=36)
    for (name, g), col in zip(df.groupby("group", sort=False), (C1, C2, C3)):
        ax.scatter(g.qber_z, g.qber_x, s=46, color=col, edgecolor="white", linewidth=1.2, label=name, zorder=3)
    ax.text(lim * 0.62, lim * 0.12, "Z'de daha çok hata\n(enerji kaybı |1⟩→|0⟩)", color=INK_2, fontsize=9)
    ax.text(lim * 0.22, lim * 0.82, "X'te daha çok hata\n(Eve çoğunlukla Z'de ölçüyor,\nX durumlarını bozuyor)",
            color=INK_2, fontsize=9)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    _style(ax, "Baz asimetrisi hem kanaldan hem Eve'den gelebilir", "QBER (Z bazı)", "QBER (X bazı)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.13), fontsize=9)
    fig.tight_layout()
    return fig


DEFAULT_SAMPLER = ChannelSampler(depolarizing=(0.0, 0.06), amp_damping=(0.0, 0.06), readout=(0.0, 0.02))


def experiment_random_channel(n_qubits=1000, sessions=80, seed=30, sampler: ChannelSampler = DEFAULT_SAMPLER):
    rng = np.random.default_rng(seed)
    rows = []
    for rate in (0.0, 0.05, 0.10):
        for _ in range(sessions):
            ch = sampler.sample(rng)
            atk = InterceptResend(rate=rate) if rate > 0 else NoAttack()
            res = run_bb84(n_qubits, atk, channel=ch, seed=int(rng.integers(0, 2**31)))
            rows.append({"rate": rate, "qber": qber(res), **qber_by_basis(res), **ch.as_dict()})
    return pd.DataFrame(rows)


def best_threshold_accuracy(clean: np.ndarray, attacked: np.ndarray) -> tuple[float, float]:
    vals = np.sort(np.concatenate([clean, attacked]))
    y = np.r_[np.zeros(len(clean)), np.ones(len(attacked))]
    x = np.r_[clean, attacked]
    accs = [((x > t) == y).mean() for t in vals]
    i = int(np.argmax(accs))
    return float(accs[i]), float(vals[i])


def plot_random_channel(df):
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    bins = np.linspace(0, df.qber.max() * 1.05, 28)
    labels = {0.0: ("Saldırı yok", C1), 0.05: ("Eve r = 0.05", C2), 0.10: ("Eve r = 0.10", C3)}
    for r, (lab, col) in labels.items():
        v = df[df.rate == r].qber
        ax.hist(v, bins=bins, histtype="stepfilled", alpha=0.18, color=col)
        ax.hist(v, bins=bins, histtype="step", lw=2, color=col, label=f"{lab}  (ort. {v.mean():.3f})")
    clean = df[df.rate == 0].qber.to_numpy()
    for r, y in ((0.05, 0.93), (0.10, 0.85)):
        acc, _ = best_threshold_accuracy(clean, df[df.rate == r].qber.to_numpy())
        ax.text(0.99, y, f"En iyi QBER eşiği, temiz vs r={r:.2f}: doğruluk {acc:.0%}", transform=ax.transAxes,
                ha="right", color=INK, fontsize=9)
    _style(ax, "Kanal her oturumda değişince dağılımlar üst üste biniyor", "Oturum QBER'i", "Oturum sayısı")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.8))
    fig.tight_layout()
    return fig


def run_all(quick=False):
    k = {"reps": 2} if quick else {}
    s = {"sessions": 15} if quick else {}
    return {
        "breidbart": experiment_breidbart(**k),
        "basis": experiment_basis_asymmetry(**s),
        "random": experiment_random_channel(**({"sessions": 25} if quick else {})),
    }


def save_all(outdir: Path, quick=False, data=None):
    outdir.mkdir(parents=True, exist_ok=True)
    data = data or run_all(quick)
    figs = {
        "breidbart_vs_intercept_resend": plot_breidbart(data["breidbart"]),
        "basis_asymmetry_confounder": plot_basis_asymmetry(data["basis"]),
        "random_channel_qber_overlap": plot_random_channel(data["random"]),
    }
    paths = {}
    for name, fig in figs.items():
        p = outdir / f"{name}.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths[name] = p
    for name, df in data.items():
        df.to_csv(outdir.parent / f"phase2_{name}.csv", index=False)
    return paths
