from __future__ import annotations

import numpy as np

from .bb84 import BB84Result


def qber(result: BB84Result, sample_fraction: float = 1.0, rng: np.random.Generator | None = None) -> float:
    a, b = result.sifted_alice, result.sifted_bob
    if len(a) == 0:
        return float("nan")
    if sample_fraction < 1.0:
        rng = rng or np.random.default_rng()
        idx = rng.choice(len(a), max(1, int(len(a) * sample_fraction)), replace=False)
        a, b = a[idx], b[idx]
    return float(np.mean(a != b))


def qber_by_basis(result: BB84Result) -> dict:
    out = {}
    m = result.sift_mask
    for basis, name in [(0, "z"), (1, "x")]:
        sel = m & (result.alice_bases == basis)
        out[f"qber_{name}"] = float(np.mean(result.alice_bits[sel] != result.bob_bits[sel])) if sel.any() else float("nan")
    return out


def secure_key_rate_estimate(q: float) -> float:
    if q <= 0:
        return 1.0
    if q >= 0.5:
        return 0.0
    h = -q * np.log2(q) - (1 - q) * np.log2(1 - q)
    return max(0.0, 1 - 2 * h)


def eve_information(result: BB84Result) -> dict:
    if result.eve_bits is None:
        return {"eve_guess_acc": float("nan"), "eve_known_frac": 0.0}
    m = result.sift_mask
    att = m & result.eve_mask
    if not att.any():
        return {"eve_guess_acc": float("nan"), "eve_known_frac": 0.0}
    correct = result.eve_bits[att] == result.alice_bits[att]
    return {"eve_guess_acc": float(correct.mean()), "eve_known_frac": float(correct.sum() / m.sum())}
