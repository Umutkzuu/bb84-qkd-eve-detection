from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detection.features import extract_features, make_labels
from qkd import Channel, ChannelSampler, make_attack, run_bb84

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **k: x


def build_jobs(cfg, n_sess, rng):
    jobs = []
    mode = cfg.get("channel_mode", "grid")
    sampler = ChannelSampler.from_config(cfg["channel_sampler"]) if mode == "random" else None
    for atk_cfg in cfg["attacks"]:
        atk_cfg = dict(atk_cfg)
        weight = atk_cfg.pop("weight", 1)
        n = int(round(n_sess * weight))
        if mode == "random":
            jobs += [(atk_cfg, sampler.sample(rng)) for _ in range(n)]
        else:
            jobs += [(atk_cfg, Channel(depolarizing=p)) for p in cfg["noise_levels"] for _ in range(n)]
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    ap.add_argument("--sessions", type=int, help="config'teki sessions_per_setting değerini ezer")
    ap.add_argument("--output", help="config'teki output yolunu ezer")
    ap.add_argument("--seed", type=int, help="config'teki seed'i ezer (ör. ayrı ayar/test seti için)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    n_sess = args.sessions or cfg["sessions_per_setting"]
    rng = np.random.default_rng(args.seed if args.seed is not None else cfg["seed"])

    rows = []
    for atk_cfg, channel in tqdm(build_jobs(cfg, n_sess, rng), desc="sessions"):
        atk_cfg = dict(atk_cfg)
        attack = make_attack(atk_cfg.pop("name"), **atk_cfg)
        s = int(rng.integers(0, 2**31))
        res = run_bb84(cfg["n_qubits"], attack, channel=channel, seed=s)
        rows.append({**extract_features(res, cfg["sample_fraction"], seed=s), **make_labels(res), "seed": s})

    out = ROOT / (args.output or cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"{len(df)} oturum -> {out}")
    print(f"Sınıf dengesi: saldırı={df.label_attack.mean():.0%}, temiz={1 - df.label_attack.mean():.0%}")
    print(df.groupby(["label_attack_type", "label_attack_rate"])["qber"].agg(["count", "mean"]).round(4))


if __name__ == "__main__":
    main()
