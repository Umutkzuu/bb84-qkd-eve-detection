import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detection.quantum import AnglePreprocessor, QuantumKernelSVC, Subsampled, pca_logreg, stratified_subsample


def _toy(n=120, d=6, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, d)), columns=[f"f{i}" for i in range(d)])
    y = (X.f0 + 0.5 * X.f1 + rng.normal(0, 0.3, n) > 0).astype(int).to_numpy()
    return X, y


def test_angle_range():
    X, _ = _toy()
    Z = AnglePreprocessor(4, bandwidth=0.5).fit(X.iloc[:80]).transform(X)
    assert Z.shape == (120, 4) and Z.min() >= 0 and Z.max() <= 0.5 * np.pi + 1e-9


def test_kernel_properties():
    X, y = _toy()
    q = QuantumKernelSVC(n_components=3, bandwidth=0.5).fit(X, y)
    K = q.kernel_matrix(q.Xtr_[:20])
    assert np.allclose(np.diag(K), 1.0) and np.allclose(K, K.T)
    assert K.min() >= -1e-9 and K.max() <= 1 + 1e-9
    assert np.all(np.linalg.eigvalsh(K) > -1e-8)


def test_qsvc_learns_and_clones():
    X, y = _toy(200)
    q = clone(QuantumKernelSVC(columns=("f0", "f1", "f2"), bandwidth=0.25, C=10)).fit(X.iloc[:140], y[:140])
    assert (q.predict(X.iloc[140:]) == y[140:]).mean() > 0.75


def test_noise_models():
    X, y = _toy()
    clean = QuantumKernelSVC(n_components=3, bandwidth=0.5).fit(X, y)
    noisy = QuantumKernelSVC(n_components=3, bandwidth=0.5, depol=0.01, shots=64).fit(X, y)
    Kc = clean._noisy(clean.kernel_matrix(clean.Xtr_[:15]), symmetric=True)
    Kn = noisy._noisy(noisy.kernel_matrix(noisy.Xtr_[:15]), symmetric=True)
    off = ~np.eye(15, dtype=bool)
    assert np.allclose(Kn, Kn.T)
    assert Kn[off].std() < Kc[off].std() + 0.2
    assert set(np.unique(np.round(Kn[off] * 64))).issubset(set(range(65)))


def test_stratified_subsample():
    y = np.r_[np.zeros(700), np.ones(300)].astype(int)
    idx = stratified_subsample(y, 100, 0)
    assert len(idx) == 100 and abs(y[idx].mean() - 0.3) < 0.02


def test_subsampled_wrapper():
    X, y = _toy(200)
    m = Subsampled(pca_logreg(3), max_train=60).fit(X, y)
    assert len(m.est_[-1].coef_[0]) == 3
