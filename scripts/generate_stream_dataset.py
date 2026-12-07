from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detection.stream import DriftingChannel, add_context_features, simulate_stream
from qkd import ChannelSampler

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **k: x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/streams.yaml"))
    ap.add_argument("--streams", type=int)
    ap.add_argument("--output")
    ap.add_argument("--seed", type=int, help="config'teki seed'i ezer (ör. ayrı ayar/test seti için)")
    ap.add_argument("--recontext", action="store_true",
                    help="simülasyonu tekrarlama, mevcut CSV'de sadece bağlam özelliklerini yeniden hesapla")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    out = ROOT / (args.output or cfg["output"])

    if args.recontext:
        df = pd.read_csv(out)
        df = add_context_features(df.drop(columns=[c for c in df.columns if c.startswith("ctx_")]), **cfg["context"])
        df.to_csv(out, index=False)
        print(f"Bağlam özellikleri yeniden hesaplandı -> {out}")
        return
    rng = np.random.default_rng(args.seed if args.seed is not None else cfg["seed"])
    drift = DriftingChannel(ChannelSampler.from_config(cfg["channel_sampler"]), cfg["drift_step_frac"])

    n = args.streams or cfg["n_streams"]
    dfs = []
    for sid in tqdm(range(n), desc="streams"):
        attacked = rng.random() < cfg["attacked_stream_frac"]
        atk = dict(cfg["attack_choices"][rng.integers(len(cfg["attack_choices"]))]) if attacked else None
        start = int(rng.integers(*cfg["attack_start_range"])) if attacked else None
        dfs.append(simulate_stream(sid, cfg["sessions_per_stream"], cfg["n_qubits"], drift, atk, start, rng,
                                   cfg["sample_fraction"]))
    df = add_context_features(pd.concat(dfs, ignore_index=True), **cfg["context"])

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{df.stream_id.nunique()} akış, {len(df)} oturum -> {out}")
    print(f"Saldırılı oturum oranı: {df.label_attack.mean():.0%}")


if __name__ == "__main__":
    main()
