import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qkd import (Breidbart, Channel, ChannelSampler, InterceptResend, NoAttack, eve_information,
                 qber, qber_by_basis, run_bb84)
from qkd.theory import EVE_GUESS_ACC, qber_amp_damping


def test_breidbart_same_qber_more_info():
    ir = [run_bb84(1500, InterceptResend(rate=1.0), seed=s) for s in range(3)]
    bb = [run_bb84(1500, Breidbart(rate=1.0), seed=s) for s in range(3)]
    assert abs(np.mean([qber(r) for r in bb]) - 0.25) < 0.03
    acc_ir = np.mean([eve_information(r)["eve_guess_acc"] for r in ir])
    acc_bb = np.mean([eve_information(r)["eve_guess_acc"] for r in bb])
    assert abs(acc_bb - EVE_GUESS_ACC["breidbart"]) < 0.03
    assert acc_bb > acc_ir + 0.05


def test_amplitude_damping_is_asymmetric():
    v = [qber_by_basis(run_bb84(2000, NoAttack(), channel=Channel(amp_damping=0.2), seed=s)) for s in range(3)]
    th = qber_amp_damping(0.2)
    assert abs(np.mean([x["qber_z"] for x in v]) - th["z"]) < 0.02
    assert np.mean([x["qber_z"] for x in v]) > np.mean([x["qber_x"] for x in v]) + 0.02


def test_readout_only_affects_bob():
    r = run_bb84(3000, InterceptResend(rate=1.0), channel=Channel(readout=0.1), seed=1)
    assert abs(eve_information(r)["eve_guess_acc"] - 0.75) < 0.04


def test_sampler_ranges():
    rng = np.random.default_rng(0)
    s = ChannelSampler(depolarizing=(0.01, 0.02), amp_damping=(0, 0), readout=(0.0, 0.01))
    for _ in range(20):
        c = s.sample(rng)
        assert 0.01 <= c.depolarizing <= 0.02 and c.amp_damping == 0 and c.readout <= 0.01
