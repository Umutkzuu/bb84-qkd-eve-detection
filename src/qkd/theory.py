from __future__ import annotations

import numpy as np


def qber_intercept_resend(rate):
    return np.asarray(rate, dtype=float) / 4.0


def qber_depolarizing(p):
    return np.asarray(p, dtype=float) / 2.0


def combine_flips(e1, e2):
    e1, e2 = np.asarray(e1, dtype=float), np.asarray(e2, dtype=float)
    return e1 + e2 - 2 * e1 * e2


def qber_theory(rate, p):
    return combine_flips(qber_intercept_resend(rate), qber_depolarizing(p))


def qber_amp_damping(gamma):
    g = np.asarray(gamma, dtype=float)
    z = g / 2
    x = (1 - np.sqrt(1 - g)) / 2
    return {"z": z, "x": x, "avg": (z + x) / 2}


def qber_channel(rate=0.0, p=0.0, gamma=0.0, readout=0.0):
    ad = qber_amp_damping(gamma)
    out = {}
    for b in ("z", "x"):
        e = combine_flips(qber_intercept_resend(rate), qber_depolarizing(p))
        e = combine_flips(e, ad[b])
        out[b] = combine_flips(e, readout)
    out["avg"] = (out["z"] + out["x"]) / 2
    return out


EVE_GUESS_ACC = {"intercept_resend": 0.75, "breidbart": float(np.cos(np.pi / 8) ** 2)}


def binary_entropy(q):
    q = np.clip(np.asarray(q, dtype=float), 1e-12, 1 - 1e-12)
    return -q * np.log2(q) - (1 - q) * np.log2(1 - q)


def key_rate_theory(q):
    return np.maximum(0.0, 1 - 2 * binary_entropy(q))


QBER_SECURITY_THRESHOLD = 0.110
