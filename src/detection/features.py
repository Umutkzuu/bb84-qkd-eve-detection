from __future__ import annotations

import numpy as np

from qkd.bb84 import BB84Result
from qkd.metrics import eve_information, qber, qber_by_basis


def _longest_run(x: np.ndarray) -> int:
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def _cond_qber(result: BB84Result, basis: int, bit: int) -> float:
    sel = result.sift_mask & (result.alice_bases == basis) & (result.alice_bits == bit)
    return float(np.mean(result.alice_bits[sel] != result.bob_bits[sel])) if sel.any() else float("nan")


def _window_stats(errors: np.ndarray, w: int = 32) -> tuple[float, float]:
    if len(errors) < 2 * w:
        return 0.0, float(errors.mean()) if len(errors) else 0.0
    n = len(errors) // w
    rates = errors[: n * w].reshape(n, w).mean(axis=1)
    return float(rates.std()), float(rates.max())


def extract_features(result: BB84Result, sample_fraction: float = 0.5, seed: int | None = None) -> dict:
    rng = np.random.default_rng(seed)
    errors = (result.sifted_alice != result.sifted_bob).astype(int)
    n = result.meta["n_qubits"]

    feats = {
        "qber": qber(result),
        "qber_sampled": qber(result, sample_fraction, rng),
        **qber_by_basis(result),
        "sift_ratio": float(result.sift_mask.mean()),
        "err_longest_run": _longest_run(errors) / max(1, len(errors)),
        "err_autocorr_lag1": float(np.corrcoef(errors[:-1], errors[1:])[0, 1]) if errors.std() > 0 and len(errors) > 2 else 0.0,
        "bob_ones_ratio": float(result.sifted_bob.mean()) if len(errors) else 0.5,
        "n_qubits": n,
    }
    diff = np.nan_to_num(feats["qber_z"]) - np.nan_to_num(feats["qber_x"])
    feats["qber_basis_gap"] = abs(diff)
    feats["qber_basis_diff"] = diff

    for b, bn in ((0, "z"), (1, "x")):
        for bit in (0, 1):
            feats[f"qber_{bn}{bit}"] = _cond_qber(result, b, bit)
    z0, z1 = np.nan_to_num(feats["qber_z0"]), np.nan_to_num(feats["qber_z1"])
    x0, x1 = np.nan_to_num(feats["qber_x0"]), np.nan_to_num(feats["qber_x1"])
    feats["z1_minus_z0"] = z1 - z0
    feats["x_bit_asym"] = x1 - x0
    feats["qber_symmetric_est"] = (min(z0, z1) + (x0 + x1) / 2) / 2

    for b, bn in ((0, "z"), (1, "x")):
        sel = result.sift_mask & (result.bob_bases == b)
        feats[f"bob_zero_bias_{bn}"] = float(0.5 - result.bob_bits[sel].mean()) if sel.any() else 0.0

    feats["win_qber_std"], feats["win_qber_max"] = _window_stats(errors)
    return feats


def make_labels(result: BB84Result) -> dict:
    info = eve_information(result)
    return {
        "label_attack": int(result.meta["attack"] != "none" and result.meta["attack_rate"] > 0),
        "label_attack_type": result.meta["attack"],
        "label_attack_rate": result.meta["attack_rate"],
        "info_eve_known_frac": info["eve_known_frac"],
        "info_ch_depolarizing": result.meta.get("ch_depolarizing", result.meta.get("depolarizing_p", 0.0)),
        "info_ch_amp_damping": result.meta.get("ch_amp_damping", 0.0),
        "info_ch_readout": result.meta.get("ch_readout", 0.0),
    }


FEATURES_QBER = ["qber_sampled"]
FEATURES_V1 = ["qber_sampled", "qber_z", "qber_x", "qber_basis_gap", "qber_basis_diff", "sift_ratio",
               "err_longest_run", "err_autocorr_lag1", "bob_ones_ratio"]
FEATURES_V2 = FEATURES_V1 + ["qber_z0", "qber_z1", "qber_x0", "qber_x1", "z1_minus_z0", "x_bit_asym",
                             "qber_symmetric_est", "bob_zero_bias_z", "bob_zero_bias_x",
                             "win_qber_std", "win_qber_max"]
FEATURES_ORACLE = FEATURES_V2 + ["info_ch_depolarizing", "info_ch_amp_damping", "info_ch_readout"]

FEATURES_STREAM = ["ctx_qber_delta", "ctx_qber_z", "ctx_sym_delta", "ctx_z1z0_delta", "ctx_cusum"]

FEATURE_SETS = {
    "QBER": FEATURES_QBER,
    "v1 (Aşama 0–2)": FEATURES_V1,
    "v2 (Aşama 3)": FEATURES_V2,
    "Oracle (kanal biliniyor)": FEATURES_ORACLE,
}
