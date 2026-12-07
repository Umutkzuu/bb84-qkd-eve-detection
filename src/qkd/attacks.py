from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Attack:
    name: str = "base"
    rate: float = 0.0

    def sample_mask(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.random(n) < self.rate

    def sample_angles(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, 2, n) * (np.pi / 2)

    def angles_to_labels(self, angles: np.ndarray) -> np.ndarray:
        lab = np.full(len(angles), 2)
        lab[np.isclose(angles, 0)] = 0
        lab[np.isclose(angles, np.pi / 2)] = 1
        return lab


@dataclass
class NoAttack(Attack):
    name: str = "none"
    rate: float = 0.0


@dataclass
class InterceptResend(Attack):
    name: str = "intercept_resend"
    rate: float = 1.0


@dataclass
class BiasedInterceptResend(Attack):
    name: str = "biased_intercept_resend"
    rate: float = 1.0
    p_x: float = 0.2

    def sample_angles(self, n, rng):
        return (rng.random(n) < self.p_x).astype(float) * (np.pi / 2)


@dataclass
class Breidbart(Attack):
    name: str = "breidbart"
    rate: float = 1.0

    def sample_angles(self, n, rng):
        return np.full(n, np.pi / 4)


ATTACKS = {
    "none": NoAttack,
    "intercept_resend": InterceptResend,
    "biased_intercept_resend": BiasedInterceptResend,
    "breidbart": Breidbart,
}


def make_attack(name: str, **kwargs) -> Attack:
    return ATTACKS[name](**kwargs)
