import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from analysis import phase3 as p3
from analysis import phase5 as p5

R, D, F = ROOT / "results", ROOT / "data/processed", ROOT / "results/figures"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    s_tr, s_te = pd.read_csv(D / "sessions.csv"), pd.read_csv(D / "sessions_test.csv")
    st_tr, st_te = pd.read_csv(D / "streams.csv"), pd.read_csv(D / "streams_test.csv")
    S, ST = p5.frozen_models(ROOT)

    if args.force or not (R / "phase5_scores_streams.csv").exists():
        summ_s, sc_s = p5.final_evaluation(s_tr, s_te, S)
        summ_st, sc_st = p5.final_evaluation(st_tr, st_te, ST, groups="stream_id")
        summ_s.to_csv(R / "phase5_final_sessions.csv", index=False); sc_s.to_csv(R / "phase5_scores_sessions.csv", index=False)
        summ_st.to_csv(R / "phase5_final_streams.csv", index=False); sc_st.to_csv(R / "phase5_scores_streams.csv", index=False)
    summ_s, sc_s = pd.read_csv(R / "phase5_final_sessions.csv"), pd.read_csv(R / "phase5_scores_sessions.csv")
    summ_st, sc_st = pd.read_csv(R / "phase5_final_streams.csv"), pd.read_csv(R / "phase5_scores_streams.csv")

    ci_s, boot_s = p5.bootstrap_ci(sc_s, list(summ_s.model))
    ci_st, boot_st = p5.bootstrap_ci(sc_st, list(summ_st.model), groups="stream_id")
    ci_s.to_csv(R / "phase5_ci_sessions.csv", index=False); ci_st.to_csv(R / "phase5_ci_streams.csv", index=False)
    diffs = [
        p5.paired_diff(boot_s, "LogReg (v2)", "QBER eşiği"),
        p5.paired_diff(boot_s, "QSVC (PCA-4, 4 qubit)", "LogReg (PCA-4)"),
        p5.paired_diff(boot_st, "LogReg (v2 + bağlam)", "LogReg (v2, bağlamsız)"),
        p5.paired_diff(boot_st, "QSVC (seçilmiş 4, 4 qubit)", "LogReg (v2 + bağlam)"),
        p5.paired_diff(boot_st, "CUSUM (etiketsiz)", "LogReg (v2 + bağlam)"),
        p5.paired_diff(boot_st, "LogReg (v2 + bağlam)", "QBER eşiği"),
    ]
    pd.DataFrame(diffs).to_csv(R / "phase5_paired_diffs.csv", index=False)

    det_s = p5.detection_by_rate(sc_s, summ_s, list(summ_s.model)); det_s.to_csv(R / "phase5_detection_sessions.csv", index=False)
    det_st = p5.detection_by_rate(sc_st, summ_st, list(summ_st.model)); det_st.to_csv(R / "phase5_detection_streams.csv", index=False)

    cus = p3.cusum_alarm_table(st_te, hs=(5, 8, 12)); cus.to_csv(R / "phase5_cusum_test.csv", index=False)

    cm, bal = p5.multiclass_attack_type(s_tr, s_te); cm.to_csv(R / "phase5_multiclass_cm.csv")
    reg, te_att, preds = p5.leak_regression(s_tr, s_te); reg.to_csv(R / "phase5_leak_regression.csv")

    p5.plot_final_auc(summ_s, ci_s, "Test seti: bağımsız oturumlar").savefig(F / "phase5_final_auc_sessions.png", dpi=160)
    p5.plot_final_auc(summ_st, ci_st, "Test seti: oturum akışları").savefig(F / "phase5_final_auc_streams.png", dpi=160)
    p5.plot_roc(sc_st, ["QBER eşiği", "LogReg (v2, bağlamsız)", "LogReg (v2 + bağlam)", "QSVC (seçilmiş 4, 4 qubit)",
                        "CUSUM (etiketsiz)"], "ROC: test akışları").savefig(F / "phase5_roc_streams.png", dpi=160)
    p5.plot_roc(sc_s, ["QBER eşiği", "LogReg (v2)", "Random Forest (v2)", "QSVC (PCA-4, 4 qubit)"],
                "ROC: test oturumları").savefig(F / "phase5_roc_sessions.png", dpi=160)
    p5.plot_detection_limit(det_st, ["QBER eşiği", "LogReg (v2, bağlamsız)", "LogReg (v2 + bağlam)",
                                     "QSVC (seçilmiş 4, 4 qubit)", "CUSUM (etiketsiz)"],
                            "Tespit sınırı: test akışları (eşikler eğitim verisinde FPR = %5'e göre seçildi)"
                            ).savefig(F / "phase5_detection_limit_streams.png", dpi=160)
    p5.plot_detection_limit(det_s, ["QBER eşiği", "LogReg (v2)", "QSVC (PCA-4, 4 qubit)"],
                            "Tespit sınırı: test oturumları (FPR = %5)").savefig(F / "phase5_detection_limit_sessions.png", dpi=160)
    p5.plot_confusions(sc_st, summ_st, ["QBER eşiği", "LogReg (v2 + bağlam)", "CUSUM (etiketsiz)"],
                       "Karışıklık matrisleri: test akışları (FPR = %5 eşiği)").savefig(F / "phase5_confusion_streams.png", dpi=160)
    p5.plot_multiclass(cm, bal).savefig(F / "phase5_multiclass.png", dpi=160)
    best = reg.r2.idxmax()
    p5.plot_leak(te_att, preds[best], best, reg.loc[best, "r2"], reg.loc[best, "mae"]).savefig(F / "phase5_leak_regression.png", dpi=160)

    summary = {
        "sessions": summ_s.merge(ci_s, on="model").round(4).to_dict("records"),
        "streams": summ_st.merge(ci_st, on="model").round(4).to_dict("records"),
        "paired_diffs": pd.DataFrame(diffs).round(4).to_dict("records"),
        "cusum_test": cus.round(3).to_dict("records"),
        "multiclass_bal_acc": round(bal, 4),
        "leak_regression": reg.round(4).to_dict("index"),
    }
    (R / "phase5_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    pd.set_option("display.width", 220)
    print(summ_st.merge(ci_st, on="model")[["model", "roc_auc", "auc_ci_low", "auc_ci_high", "tpr_at_fpr5", "fpr_realized"]].round(3).to_string())
    print(pd.DataFrame(diffs).round(4).to_string())
    print(cm); print("bal acc", round(bal, 3)); print(reg.round(3))
    print(cus.round(2).to_string())
