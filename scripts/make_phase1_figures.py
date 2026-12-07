import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis.phase1 import save_all

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    for name, p in save_all(ROOT / "results/figures", quick=args.quick).items():
        print(f"{name:28s} -> {p.relative_to(ROOT)}")
