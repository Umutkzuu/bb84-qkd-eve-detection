from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detection.classical import get_models
from detection.evaluate import cross_validate, summarize
from detection.features import FEATURES_ORACLE, FEATURES_QBER, FEATURES_STREAM, FEATURES_V1, FEATURES_V2

SETS = {"qber": FEATURES_QBER, "v1": FEATURES_V1, "v2": FEATURES_V2, "oracle": FEATURES_ORACLE,
        "ctx": FEATURES_STREAM, "v2+ctx": FEATURES_V2 + FEATURES_STREAM}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed/sessions.csv"))
    ap.add_argument("--features", default="v2", choices=SETS)
    ap.add_argument("--groups", default=None, help="gruplu CV sütunu (akışlar için stream_id)")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    cv = cross_validate(df, SETS[args.features], get_models(), k=args.k, groups=args.groups)
    summ = summarize(cv)
    pd.set_option("display.width", 200)
    print(summ.to_string())
    out = ROOT / "results/classical_report.json"
    out.write_text(json.dumps({"data": Path(args.data).name, "features": args.features, "k": args.k,
                               "results": summ.to_dict(orient="index")}, indent=2, ensure_ascii=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
