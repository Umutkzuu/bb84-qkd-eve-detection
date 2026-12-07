import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analysis.phase5 import _oof_threshold, bootstrap_ci, detection_by_rate, paired_diff
from detection.classical import get_models


def _scores(n=400, seed=0, groups=False):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    d = pd.DataFrame({"label_attack": y, "label_attack_rate": np.where(y == 1, 0.1, 0.0),
                      "label_attack_type": np.where(y == 1, "intercept_resend", "none"),
                      "good": y + rng.normal(0, 0.7, n), "bad": rng.normal(size=n)})
    if groups:
        d["stream_id"] = np.repeat(np.arange(n // 20), 20)
    return d


def test_bootstrap_ci_contains_point_and_orders_models():
    s = _scores()
    ci, boot = bootstrap_ci(s, ["good", "bad"], n_boot=200)
    g = ci.set_index("model")
    assert g.loc["good", "auc_ci_low"] > 0.75 and g.loc["bad", "auc_ci_high"] < 0.65
    d = paired_diff(boot, "good", "bad")
    assert d["ci_low"] > 0


def test_cluster_bootstrap_runs():
    s = _scores(groups=True)
    ci, _ = bootstrap_ci(s, ["good"], groups="stream_id", n_boot=100)
    assert ci.auc_ci_low[0] < ci.auc_ci_high[0]


def test_oof_threshold_gives_target_fpr():
    rng = np.random.default_rng(1)
    n = 1000
    X = pd.DataFrame({"a": rng.normal(size=n)})
    y = (X.a + rng.normal(0, 1, n) > 0).astype(int).to_numpy()
    thr = _oof_threshold(get_models()["logreg"], X, y)
    m = get_models()["logreg"].fit(X, y)
    fpr = (m.predict_proba(X)[:, 1][y == 0] > thr).mean()
    assert 0.02 < fpr < 0.09


def test_detection_by_rate_reports_fpr_row():
    s = _scores()
    summ = pd.DataFrame({"model": ["good"], "thr_fpr5": [np.quantile(s.good[s.label_attack == 0], 0.95)]})
    det = detection_by_rate(s, summ, ["good"])
    assert abs(det[det.attack_type == "none"].tpr.iloc[0] - 0.05) < 0.02
