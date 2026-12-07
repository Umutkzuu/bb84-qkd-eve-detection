from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit_aer import AerSimulator

from .attacks import Attack, NoAttack
from .channel import Channel


@dataclass
class BB84Result:
    alice_bits: np.ndarray
    alice_bases: np.ndarray
    bob_bases: np.ndarray
    bob_bits: np.ndarray
    eve_mask: np.ndarray
    eve_bases: np.ndarray
    eve_bits: np.ndarray = None
    meta: dict = field(default_factory=dict)

    @property
    def sift_mask(self) -> np.ndarray:
        return self.alice_bases == self.bob_bases

    @property
    def sifted_alice(self) -> np.ndarray:
        return self.alice_bits[self.sift_mask]

    @property
    def sifted_bob(self) -> np.ndarray:
        return self.bob_bits[self.sift_mask]


def _chunk_circuit(a_bits, a_bases, b_bases, e_mask, e_angles, channel_noise: bool):
    e_angles = np.asarray(e_angles, dtype=float)
    if e_angles.size and set(np.unique(e_angles)) <= {0.0, 1.0}:
        e_angles = e_angles * (np.pi / 2)

    k = len(a_bits)
    q = QuantumRegister(k, "q")
    c_bob = ClassicalRegister(k, "bob")
    c_eve = ClassicalRegister(k, "eve")
    qc = QuantumCircuit(q, c_eve, c_bob)

    for i in range(k):
        if a_bits[i]:
            qc.x(i)
        if a_bases[i]:
            qc.h(i)
    qc.barrier()

    for i in range(k):
        if e_mask[i]:
            th = e_angles[i]
            if np.isclose(th, np.pi / 2):
                qc.h(i); qc.measure(i, c_eve[i]); qc.h(i)
            elif np.isclose(th, 0):
                qc.measure(i, c_eve[i])
            else:
                qc.ry(-th, i); qc.measure(i, c_eve[i]); qc.ry(th, i)
    qc.barrier()

    if channel_noise:
        for i in range(k):
            qc.id(i)

    for i in range(k):
        if b_bases[i]:
            qc.h(i)
        qc.measure(i, c_bob[i])
    return qc


def run_bb84(
    n_qubits: int = 512,
    attack: Attack | None = None,
    depolarizing_p: float = 0.0,
    chunk_size: int = 24,
    seed: int | None = None,
    channel: Channel | None = None,
) -> BB84Result:
    rng = np.random.default_rng(seed)
    attack = attack or NoAttack()
    channel = channel or Channel(depolarizing=depolarizing_p)

    a_bits = rng.integers(0, 2, n_qubits)
    a_bases = rng.integers(0, 2, n_qubits)
    b_bases = rng.integers(0, 2, n_qubits)
    e_mask = attack.sample_mask(n_qubits, rng)
    e_angles = attack.sample_angles(n_qubits, rng)

    clifford = not (channel.amp_damping > 0 or np.any(~np.isclose(e_angles[e_mask] % (np.pi / 2), 0)))
    sim = AerSimulator(method="stabilizer" if clifford else "matrix_product_state",
                       noise_model=channel.noise_model(), seed_simulator=int(rng.integers(0, 2**31)))

    circuits = []
    for s in range(0, n_qubits, chunk_size):
        sl = slice(s, s + chunk_size)
        circuits.append(_chunk_circuit(a_bits[sl], a_bases[sl], b_bases[sl], e_mask[sl], e_angles[sl],
                                       channel.has_quantum_noise))

    res = sim.run(circuits, shots=1, memory=True).result()

    bob_bits, eve_bits = [], []
    for idx in range(len(circuits)):
        bob_str, eve_str = res.get_memory(idx)[0].split(" ")
        bob_bits.extend(int(b) for b in reversed(bob_str))
        eve_bits.extend(int(b) for b in reversed(eve_str))
    bob_bits = channel.apply_readout(np.array(bob_bits[:n_qubits]), rng)
    eve_bits = np.where(e_mask, np.array(eve_bits[:n_qubits]), -1)

    return BB84Result(
        alice_bits=a_bits,
        alice_bases=a_bases,
        bob_bases=b_bases,
        bob_bits=bob_bits,
        eve_mask=e_mask,
        eve_bases=attack.angles_to_labels(e_angles),
        eve_bits=eve_bits,
        meta={"attack": attack.name, "attack_rate": attack.rate, "depolarizing_p": channel.depolarizing,
              "n_qubits": n_qubits, **channel.as_dict()},
    )
