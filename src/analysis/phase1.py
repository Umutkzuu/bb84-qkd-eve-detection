from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qkd import InterceptResend, NoAttack, qber, run_bb84
from qkd.bb84 import _chunk_circuit
from qkd.metrics import secure_key_rate_estimate
from qkd.theory import QBER_SECURITY_THRESHOLD, key_rate_theory, qber_theory

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
SEQ_BLUE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK_2)


def _sweep(rates, noises, reps, n_qubits, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for r in rates:
        for p in noises:
            for _ in range(reps):
                attack = InterceptResend(rate=r) if r > 0 else NoAttack()
                res = run_bb84(n_qubits, attack, p, seed=int(rng.integers(0, 2**31)))
                rows.append({"rate": r, "noise": p, "qber": qber(res)})
    return pd.DataFrame(rows)


def experiment_attack_rate(n_qubits=1500, reps=6, seed=1):
    return _sweep(np.linspace(0, 1, 11), [0.0], reps, n_qubits, seed)


def experiment_noise(n_qubits=1500, reps=6, seed=2):
    return _sweep([0.0], np.linspace(0, 0.3, 11), reps, n_qubits, seed)


def experiment_grid(n_qubits=1000, reps=3, seed=3):
    return _sweep(np.round(np.linspace(0, 0.5, 11), 2), np.round(np.linspace(0, 0.08, 9), 3), reps, n_qubits, seed)


def plot_qber_vs_attack(df, ax=None):
    ax = ax or plt.subplots(figsize=(7, 4.2))[1]
    g = df.groupby("rate")["qber"].agg(["mean", "std"]).reset_index()
    x = np.linspace(0, 1, 100)
    ax.plot(x, qber_theory(x, 0), color=INK_2, lw=2, ls="--", label="Teori: QBER = r / 4")
    ax.errorbar(g["rate"], g["mean"], yerr=g["std"], fmt="o", ms=8, color=BLUE, ecolor=BLUE,
                elinewidth=1.5, capsize=3, mec="white", mew=1.5, label="Simülasyon (ort. ± std)")
    ax.axhline(QBER_SECURITY_THRESHOLD, color=INK, lw=1, ls=":")
    ax.text(0.01, QBER_SECURITY_THRESHOLD + 0.006, "Güvenlik eşiği ≈ %11", color=INK_2, fontsize=9)
    _style(ax, "Eve'in saldırı oranına göre QBER (gürültüsüz kanal)", "Saldırılan qubit oranı (r)", "QBER")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.93))
    return ax


def plot_qber_vs_noise(df, ax=None):
    ax = ax or plt.subplots(figsize=(7, 4.2))[1]
    g = df.groupby("noise")["qber"].agg(["mean", "std"]).reset_index()
    x = np.linspace(0, 0.3, 100)
    ax.plot(x, qber_theory(0, x), color=INK_2, lw=2, ls="--", label="Teori: QBER = p / 2")
    ax.errorbar(g["noise"], g["mean"], yerr=g["std"], fmt="o", ms=8, color=BLUE, ecolor=BLUE,
                elinewidth=1.5, capsize=3, mec="white", mew=1.5, label="Simülasyon (ort. ± std)")
    ax.axhline(QBER_SECURITY_THRESHOLD, color=INK, lw=1, ls=":")
    ax.text(0.003, QBER_SECURITY_THRESHOLD + 0.004, "Güvenlik eşiği ≈ %11", color=INK_2, fontsize=9)
    _style(ax, "Kanal gürültüsüne göre QBER (saldırı yok)", "Depolarizing gürültü (p)", "QBER")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.93))
    return ax


def plot_key_rate(df_attack, ax=None):
    ax = ax or plt.subplots(figsize=(7, 4.2))[1]
    q = np.linspace(0, 0.15, 300)
    ax.plot(q, key_rate_theory(q), color=INK_2, lw=2, ls="--", label="Shor–Preskill: 1 − 2h(Q)")
    g = df_attack.groupby("rate")["qber"].mean().reset_index()
    g = g[g["qber"] <= 0.15]
    ax.plot(g["qber"], [secure_key_rate_estimate(v) for v in g["qber"]], "o", ms=8, color=BLUE,
            mec="white", mew=1.5, label="Simülasyon oturumları")
    for _, row in g.iterrows():
        if row["rate"] in (0.1, 0.3):
            ax.annotate(f"r = {row['rate']:.1f}", (row["qber"], secure_key_rate_estimate(row["qber"])),
                        xytext=(8, 6), textcoords="offset points", color=INK_2, fontsize=9)
    ax.axvline(QBER_SECURITY_THRESHOLD, color=INK, lw=1, ls=":")
    ax.text(QBER_SECURITY_THRESHOLD + 0.002, 0.45, "Q ≈ %11 sonrası\nanahtar üretilemez", color=INK_2, fontsize=9)
    _style(ax, "QBER arttıkça güvenli anahtar oranı düşer", "QBER (Q)", "Güvenli anahtar oranı")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False, loc="upper right")
    return ax


def plot_detection_heatmap(df, ax=None):
    from matplotlib.colors import LinearSegmentedColormap

    ax = ax or plt.subplots(figsize=(7.5, 4.8))[1]
    piv = df.groupby(["noise", "rate"])["qber"].mean().unstack("rate")
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap=cmap,
                   extent=[piv.columns.min() - 0.025, piv.columns.max() + 0.025,
                           piv.index.min() - 0.005, piv.index.max() + 0.005])
    cb = plt.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Ortalama QBER", color=INK_2)
    cb.outline.set_visible(False)

    R, P = np.meshgrid(np.linspace(0, 0.5, 200), np.linspace(0, 0.08, 200))
    gap = qber_theory(R, P) - qber_theory(0, P)
    cs = ax.contour(R, P, gap, levels=[0.015], colors=[ORANGE], linewidths=2)
    ax.annotate("Turuncu çizginin solu: zor bölge\n(Eve'in QBER katkısı < 1.5 puan)",
                xy=(0.062, 0.07), xytext=(0.1, 0.07), va="center", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK),
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))

    _style(ax, "QBER haritası: saldırı oranı × kanal gürültüsü", "Saldırılan qubit oranı (r)", "Depolarizing gürültü (p)")
    ax.grid(False)
    return ax


def plot_circuit(n=6, seed=1, attacked=(1, 4)):
    rng = np.random.default_rng(seed)
    a_bits, a_bases, b_bases, e_bases = (rng.integers(0, 2, n) for _ in range(4))
    e_mask = np.zeros(n, bool)
    e_mask[list(attacked)] = True
    qc = _chunk_circuit(a_bits, a_bases, b_bases, e_mask, e_bases, channel_noise=False)
    fig = qc.draw("mpl", fold=-1, style={"name": "bw"})
    return fig, {"alice_bits": a_bits, "alice_bases": a_bases, "bob_bases": b_bases,
                 "eve_attacked": e_mask.astype(int), "eve_bases": e_bases}


def save_all(outdir: Path, quick: bool = False):
    outdir.mkdir(parents=True, exist_ok=True)
    kw = {"reps": 2} if quick else {}
    df_a = experiment_attack_rate(**kw)
    df_n = experiment_noise(**kw)
    df_g = experiment_grid(**({"reps": 1} if quick else {}))

    paths = {}
    for name, fn, args in [
        ("qber_vs_attack_rate", plot_qber_vs_attack, (df_a,)),
        ("qber_vs_noise", plot_qber_vs_noise, (df_n,)),
        ("key_rate_vs_qber", plot_key_rate, (df_a,)),
        ("qber_heatmap_attack_noise", plot_detection_heatmap, (df_g,)),
    ]:
        ax = fn(*args)
        ax.figure.tight_layout()
        p = outdir / f"{name}.png"
        ax.figure.savefig(p, dpi=160)
        plt.close(ax.figure)
        paths[name] = p

    fig, _ = plot_circuit()
    p = outdir / "bb84_circuit.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths["bb84_circuit"] = p

    pd.concat([df_a.assign(exp="attack"), df_n.assign(exp="noise"), df_g.assign(exp="grid")]) \
        .to_csv(outdir.parent / "phase1_sweeps.csv", index=False)
    return paths
