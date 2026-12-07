from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from qkd import Channel, ChannelSampler, make_attack, run_bb84

from .features import extract_features, make_labels


@dataclass
class DriftingChannel:
    sampler: ChannelSampler
    step_frac: float = 0.04

    def walk(self, T: int, rng: np.random.Generator) -> list[Channel]:
        ranges = [self.sampler.depolarizing, self.sampler.amp_damping, self.sampler.readout]
        cur = np.array([rng.uniform(*r) for r in ranges])
        lo = np.array([r[0] for r in ranges]); hi = np.array([r[1] for r in ranges])
        out = []
        for _ in range(T):
            out.append(Channel(*map(float, cur)))
            cur = cur + rng.normal(0, self.step_frac * (hi - lo))
            cur = np.where(cur < lo, 2 * lo - cur, cur)
            cur = np.where(cur > hi, 2 * hi - cur, cur)
            cur = np.clip(cur, lo, hi)
        return out


def simulate_stream(stream_id: int, T: int, n_qubits: int, drift: DriftingChannel, attack_cfg: dict | None,
                    start: int | None, rng: np.random.Generator, sample_fraction: float = 0.5) -> pd.DataFrame:
    channels = drift.walk(T, rng)
    rows = []
    for t, ch in enumerate(channels):
        active = attack_cfg is not None and start is not None and t >= start
        cfg = dict(attack_cfg) if active else {"name": "none"}
        attack = make_attack(cfg.pop("name"), **cfg)
        s = int(rng.integers(0, 2**31))
        res = run_bb84(n_qubits, attack, channel=ch, seed=s)
        rows.append({"stream_id": stream_id, "t": t, "attack_start": start if start is not None else -1,
                     **extract_features(res, sample_fraction, seed=s), **make_labels(res),
                     "n_sifted": int(res.sift_mask.sum()), "seed": s})
    return pd.DataFrame(rows)


def add_context_features(df: pd.DataFrame, window: int = 30, min_hist: int = 4,
                         accept_z: float = 2.5, cusum_k: float = 0.5,
                         freeze_cusum: float | None = None) -> pd.DataFrame:
    out = []
    for _, g in df.sort_values(["stream_id", "t"]).groupby("stream_id", sort=False):
        g = g.copy()
        acc_q, acc_sym, acc_z1z0 = [], [], []
        cusum = 0.0
        feats = {k: [] for k in ("ctx_qber_delta", "ctx_qber_z", "ctx_sym_delta", "ctx_z1z0_delta", "ctx_cusum")}
        for _, row in g.iterrows():
            q = row["qber"]
            if len(acc_q) >= min_hist:
                bq = np.median(acc_q[-window:])
                bs = np.median(acc_sym[-window:])
                bz = np.median(acc_z1z0[-window:])
                n = max(row["n_sifted"], 1)
                sigma = np.sqrt(max(bq * (1 - bq), 1e-4) / n + np.var(acc_q[-window:]) / len(acc_q[-window:]))
                z = (q - bq) / sigma
                d, ds, dz = q - bq, row["qber_symmetric_est"] - bs, row["z1_minus_z0"] - bz
            else:
                z = d = ds = dz = 0.0
            cusum = max(0.0, cusum + z - cusum_k)
            for k, v in zip(feats, (d, z, ds, dz, cusum)):
                feats[k].append(v)
            frozen = freeze_cusum is not None and cusum > freeze_cusum
            if len(acc_q) < min_hist or (z < accept_z and not frozen):
                acc_q.append(q); acc_sym.append(row["qber_symmetric_est"]); acc_z1z0.append(row["z1_minus_z0"])
        for k, v in feats.items():
            g[k] = v
        out.append(g)
    return pd.concat(out, ignore_index=True)
