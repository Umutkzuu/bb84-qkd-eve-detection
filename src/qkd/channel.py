from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from qiskit_aer.noise import NoiseModel, amplitude_damping_error, depolarizing_error


@dataclass
class Channel:
    depolarizing: float = 0.0
    amp_damping: float = 0.0
    readout: float = 0.0

    @property
    def has_quantum_noise(self) -> bool:
        return self.depolarizing > 0 or self.amp_damping > 0

    def noise_model(self) -> NoiseModel | None:
        if not self.has_quantum_noise:
            return None
        err = None
        if self.depolarizing > 0:
            err = depolarizing_error(self.depolarizing, 1)
        if self.amp_damping > 0:
            ad = amplitude_damping_error(self.amp_damping)
            err = ad if err is None else err.compose(ad)
        nm = NoiseModel()
        nm.add_all_qubit_quantum_error(err, ["id"])
        return nm

    def apply_readout(self, bits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.readout <= 0:
            return bits
        flips = rng.random(len(bits)) < self.readout
        return bits ^ flips.astype(bits.dtype)

    def as_dict(self) -> dict:
        return {f"ch_{k}": v for k, v in asdict(self).items()}


@dataclass
class ChannelSampler:
    depolarizing: tuple[float, float] = (0.0, 0.06)
    amp_damping: tuple[float, float] = (0.0, 0.06)
    readout: tuple[float, float] = (0.0, 0.02)

    def sample(self, rng: np.random.Generator) -> Channel:
        return Channel(*(float(rng.uniform(*r)) for r in (self.depolarizing, self.amp_damping, self.readout)))

    @classmethod
    def from_config(cls, cfg: dict) -> "ChannelSampler":
        return cls(**{k: tuple(v) for k, v in cfg.items()})
