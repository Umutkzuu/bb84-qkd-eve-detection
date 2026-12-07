import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.classical import get_models
from detection.evaluate import cross_validate
from detection.features import FEATURES_V2, extract_features
from detection.stream import DriftingChannel, add_context_features
from qkd import Channel, ChannelSampler, InterceptResend, NoAttack, run_bb84


def test_amplitude_damping_fingerprint():
    f = extract_features(run_bb84(3000, NoAttack(), channel=Channel(amp_damping=0.15), seed=0))
    assert f["qber_z0"] < 0.01
    assert f["qber_z1"] > 0.10
    assert f["bob_zero_bias_z"] > 0.02


def test_eve_is_symmetric_like_depolarizing():
    f = extract_features(run_bb84(4000, InterceptResend(rate=0.4), seed=1))
    assert abs(f["z1_minus_z0"]) < 0.03
    assert abs(f["x_bit_asym"]) < 0.03


def test_drift_stays_in_bounds():
    s = ChannelSampler(depolarizing=(0.0, 0.05), amp_damping=(0.01, 0.02), readout=(0.0, 0.0))
    chans = DriftingChannel(s, step_frac=0.3).walk(200, np.random.default_rng(0))
    d = np.array([c.depolarizing for c in chans]); a = np.array([c.amp_damping for c in chans])
    assert d.min() >= 0 and d.max() <= 0.05 and a.min() >= 0.01 and a.max() <= 0.02


def _toy_stream(T=40, jump_at=25, seed=0):
    rng = np.random.default_rng(seed)
    q = 0.03 + rng.normal(0, 0.005, T)
    q[jump_at:] += 0.03
    return pd.DataFrame({"stream_id": 0, "t": np.arange(T), "qber": q, "qber_symmetric_est": q,
                         "z1_minus_z0": 0.0, "n_sifted": 256})


def test_context_is_causal():
    a = add_context_features(_toy_stream())
    b_in = _toy_stream()
    b_in.loc[b_in.t >= 30, "qber"] = 0.4
    b = add_context_features(b_in)
    cols = ["ctx_qber_delta", "ctx_qber_z", "ctx_cusum"]
    assert np.allclose(a.loc[a.t < 30, cols].to_numpy(), b.loc[b.t < 30, cols].to_numpy())


def test_cusum_reacts_to_jump():
    d = add_context_features(_toy_stream())
    assert d.loc[d.t < 25, "ctx_cusum"].max() < d.loc[d.t >= 28, "ctx_cusum"].max()


def test_grouped_cv_runs():
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame({f: rng.normal(size=n) for f in FEATURES_V2})
    df["label_attack"] = (df["qber_sampled"] + rng.normal(0, 0.5, n) > 0).astype(int)
    df["label_attack_rate"] = np.where(df.label_attack == 1, 0.05, 0.0)
    df["stream_id"] = np.repeat(np.arange(12), 10)
    cv = cross_validate(df, FEATURES_V2, {"logreg": get_models()["logreg"]}, k=3, groups="stream_id")
    assert len(cv) == 3 and cv.roc_auc.mean() > 0.6
