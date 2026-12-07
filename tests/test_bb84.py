import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qkd import InterceptResend, NoAttack, qber, run_bb84, secure_key_rate_estimate


def test_no_attack_no_noise_zero_qber():
    r = run_bb84(400, NoAttack(), 0.0, seed=1)
    assert qber(r) == 0.0


def test_sift_ratio_about_half():
    r = run_bb84(2000, NoAttack(), 0.0, seed=2)
    assert 0.45 < r.sift_mask.mean() < 0.55


def test_full_intercept_resend_qber_about_quarter():
    r = run_bb84(2000, InterceptResend(rate=1.0), 0.0, seed=3)
    assert 0.20 < qber(r) < 0.30


def test_partial_attack_scales():
    r = run_bb84(3000, InterceptResend(rate=0.4), 0.0, seed=4)
    assert 0.06 < qber(r) < 0.14


def test_key_rate_threshold():
    assert secure_key_rate_estimate(0.05) > 0
    assert secure_key_rate_estimate(0.12) == 0
