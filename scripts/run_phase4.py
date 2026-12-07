import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from analysis import phase4 as p4
from detection.features import FEATURES_STREAM, FEATURES_V2

R = ROOT / "results"
DATA = ROOT / "data/processed"
STEPS = ["tune", "vqc_tune", "compare", "select", "ablation", "noise", "noise_bw", "vqc_curve"]
OUT = {"tune": R / "phase4_tuning.json", "vqc_tune": R / "phase4_vqc_tuning.json",
       "compare": R / "phase4_comparison_cv.csv", "select": R / "phase4_selected_cv.csv",
       "ablation": R / "phase4_ablation.csv", "noise": R / "phase4_noise.csv",
       "noise_bw": R / "phase4_noise_bandwidth.csv", "vqc_curve": R / "phase4_vqc_loss.csv"}


def _tune_all():
    s_t, st_t = pd.read_csv(DATA / "sessions_tune.csv"), pd.read_csv(DATA / "streams_tune.csv")
    res = {"sessions": p4.tune(s_t, FEATURES_V2), "streams": p4.tune(st_t, FEATURES_V2 + FEATURES_STREAM, "stream_id")}
    base = (p4.QSVC_GRID, p4.RBF_GRID)
    p4.QSVC_GRID = {"bandwidth": [0.01, 0.02, 0.05], "C": [10.0, 100.0, 1000.0]}
    p4.RBF_GRID = {"svc__gamma": [0.0003, 0.001, 0.003, 0.01], "svc__C": [0.01, 0.1, 1.0]}
    ext = {"sessions": p4.tune(s_t, FEATURES_V2), "streams": p4.tune(st_t, FEATURES_V2 + FEATURES_STREAM, "stream_id")}
    p4.QSVC_GRID, p4.RBF_GRID = base
    for ds in res:
        for m in res[ds]:
            a, b = res[ds][m], ext[ds][m]
            best = a if a["best_auc"] >= b["best_auc"] else b
            res[ds][m] = {"best_params": best["best_params"], "best_auc": best["best_auc"],
                          "table": pd.concat([a["table"], b["table"]], ignore_index=True)}
    readable = {ds: {m: {"best_params": v["best_params"], "best_auc_tuning_set": round(v["best_auc"], 4),
                         "grid": v["table"].assign(params=v["table"].params.astype(str)).round(4).to_dict("records")}
                     for m, v in d.items()} for ds, d in res.items()}
    (R / "phase4_tuning.json").write_text(json.dumps(readable, indent=2, ensure_ascii=False))


def _vqc_tune():
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from detection.quantum import VQCClassifier
    df = pd.read_csv(DATA / "sessions_tune.csv")
    X, y = df[FEATURES_V2].fillna(0), df.label_attack.to_numpy()
    res = {}
    for bw in [0.1, 0.25, 0.5, 1.0]:
        aucs = [roc_auc_score(y[te], VQCClassifier(maxiter=60, max_train=200, bandwidth=bw)
                              .fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1])
                for tr, te in list(StratifiedKFold(3, shuffle=True, random_state=0).split(X, y))[:2]]
        res[bw] = float(np.mean(aucs))
    OUT["vqc_tune"].write_text(json.dumps(res))


def load_tuning() -> dict:
    j = json.loads((R / "phase4_tuning.json").read_text())
    return {ds: {m: {"best_params": v["best_params"], "best_auc": v["best_auc_tuning_set"]} for m, v in d.items()}
            for ds, d in j.items()}


def run_step(step):
    sessions = pd.read_csv(DATA / "sessions.csv")
    if step == "tune":
        _tune_all()
    elif step == "vqc_tune":
        _vqc_tune()
    elif step == "compare":
        tun = load_tuning()
        p4.compare(sessions, pd.read_csv(DATA / "streams.csv"), tun["sessions"], tun["streams"]).to_csv(OUT["compare"], index=False)
    elif step == "select":
        cv, info = p4.compare_selected(pd.read_csv(DATA / "streams.csv"), pd.read_csv(DATA / "streams_tune.csv"))
        cv.to_csv(OUT["select"], index=False)
        (R / "phase4_selected_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    elif step == "ablation":
        p4.ablation(sessions).to_csv(OUT["ablation"], index=False)
    elif step == "noise":
        tun = load_tuning()
        p4.noise_experiment(sessions, tun["sessions"]["qsvc"]["best_params"]).to_csv(OUT["noise"], index=False)
    elif step == "noise_bw":
        p4.noise_bandwidth_experiment(sessions).to_csv(OUT["noise_bw"], index=False)
    elif step == "vqc_curve":
        losses, auc = p4.vqc_training_curve(sessions)
        pd.DataFrame({"loss": losses}).to_csv(OUT["vqc_curve"], index=False)
        (R / "phase4_vqc_auc.txt").write_text(str(auc))


def figures():
    fig_dir = R / "figures"
    cv = pd.concat([pd.read_csv(OUT["compare"]), pd.read_csv(OUT["select"])], ignore_index=True)
    p4.plot_comparison(cv).savefig(fig_dir / "phase4_comparison.png", dpi=160)
    p4.plot_ablation(pd.read_csv(OUT["ablation"])).savefig(fig_dir / "phase4_ablation.png", dpi=160)
    tun = load_tuning()
    ref = cv[(cv.dataset.str.startswith("Bağımsız")) & (cv.model == "LogReg (PCA-4)")].roc_auc.mean()
    p4.plot_noise(pd.read_csv(OUT["noise"]), pd.read_csv(OUT["noise_bw"]), classical_ref=ref,
                  tuned_bw=tun["sessions"]["qsvc"]["best_params"]["bandwidth"]).savefig(fig_dir / "phase4_noise.png", dpi=160)
    p4.plot_vqc_curve(pd.read_csv(OUT["vqc_curve"]).loss.to_numpy(),
                      float((R / "phase4_vqc_auc.txt").read_text())).savefig(fig_dir / "phase4_vqc_training.png", dpi=160)
    pd.set_option("display.width", 200)
    print(cv.groupby(["dataset", "model"], sort=False)[["roc_auc", "bal_acc", "accuracy_hard"]].mean().round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=STEPS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--figures", action="store_true", help="sadece grafikleri yeniden çiz")
    args = ap.parse_args()
    if not args.figures:
        for step in (args.only or STEPS):
            if OUT[step].exists() and not args.force:
                print(f"[atla] {step} (sonuç var: {OUT[step].relative_to(ROOT)})")
                continue
            print(f"[çalışıyor] {step} ...", flush=True)
            run_step(step)
    figures()
