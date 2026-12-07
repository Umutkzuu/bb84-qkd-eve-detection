import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis import phase3 as p3
from detection.evaluate import summarize

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-block", action="store_true")
    ap.add_argument("--cusum-h", type=float, default=8.0)
    args = ap.parse_args()

    sessions = pd.read_csv(ROOT / "data/processed/sessions.csv")
    streams = pd.read_csv(ROOT / "data/processed/streams.csv")
    block = None
    if not args.skip_block:
        bp = ROOT / "results/phase3_block_size_sessions.csv"
        if bp.exists():
            block = pd.read_csv(bp)
        else:
            print("Blok boyutu deneyi çalışıyor (~4 dk)...")
            block = p3.experiment_block_size()
            block.to_csv(bp, index=False)

    paths, cv = p3.save_all(ROOT, sessions, streams, block, h=args.cusum_h)
    for name, p in paths.items():
        print(f"{name:20s} -> {p.relative_to(ROOT)}")

    summary = {}
    for (ds, fs), g in cv.groupby(["dataset", "feature_set"], sort=False):
        summary[f"{ds} | {fs}"] = summarize(g).to_dict(orient="index")
    (ROOT / "results/phase3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    pd.set_option("display.width", 200)
    print(cv.groupby(["dataset", "feature_set", "model"], sort=False)[["roc_auc", "bal_acc", "accuracy_hard"]]
          .mean().round(3).to_string())
