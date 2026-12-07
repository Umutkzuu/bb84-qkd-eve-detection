import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qkd import InterceptResend, qber, run_bb84
from qkd.theory import QBER_SECURITY_THRESHOLD, key_rate_theory, qber_theory


def test_theory_values():
    assert qber_theory(1.0, 0) == 0.25
    assert qber_theory(0, 0.1) == 0.05
    assert abs(key_rate_theory(QBER_SECURITY_THRESHOLD)) < 0.01


def test_simulation_matches_theory_with_noise():
    vals = [qber(run_bb84(1500, InterceptResend(rate=0.3), 0.04, seed=s)) for s in range(4)]
    assert abs(np.mean(vals) - qber_theory(0.3, 0.04)) < 0.02
