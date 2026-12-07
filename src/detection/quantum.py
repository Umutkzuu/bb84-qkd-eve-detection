from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC


class AnglePreprocessor(BaseEstimator):

    def __init__(self, n_components: int = 4, bandwidth: float = 1.0, columns: tuple | None = None):
        self.n_components = n_components
        self.bandwidth = bandwidth
        self.columns = columns

    def _select(self, X):
        if self.columns is None:
            return np.asarray(X, float)
        return np.asarray(X[list(self.columns)], float)

    def fit(self, X, y=None):
        steps = [StandardScaler()]
        if self.columns is None:
            steps.append(PCA(n_components=self.n_components, random_state=0))
        steps.append(MinMaxScaler(feature_range=(0, self.bandwidth * np.pi)))
        self.pipe_ = make_pipeline(*steps).fit(self._select(X))
        return self

    def transform(self, X):
        Z = self.pipe_.transform(self._select(X))
        return np.clip(Z, 0, self.bandwidth * np.pi)

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)


def _feature_map(d: int, reps: int, entanglement: str):
    from qiskit.circuit.library import zz_feature_map
    return zz_feature_map(d, reps=reps, entanglement=entanglement)


def _gate_count(fm) -> int:
    return int(sum(fm.decompose(reps=3).count_ops().values()))


class QuantumKernelSVC(BaseEstimator, ClassifierMixin):
    def __init__(self, n_components: int = 4, reps: int = 2, entanglement: str = "linear", bandwidth: float = 1.0,
                 C: float = 1.0, shots: int | None = None, depol: float = 0.0, seed: int = 0,
                 columns: tuple | None = None):
        self.columns = columns
        self.n_components = n_components
        self.reps = reps
        self.entanglement = entanglement
        self.bandwidth = bandwidth
        self.C = C
        self.shots = shots
        self.depol = depol
        self.seed = seed

    def _kernel_obj(self):
        from qiskit_machine_learning.kernels import FidelityStatevectorKernel
        d = len(self.columns) if self.columns is not None else self.n_components
        self.fm_ = _feature_map(d, self.reps, self.entanglement)
        return FidelityStatevectorKernel(feature_map=self.fm_)

    def _noisy(self, K, symmetric: bool):
        K = np.array(K, float)
        if self.depol > 0:
            lam = (1 - self.depol) ** (2 * _gate_count(self.fm_))
            K = lam * K + (1 - lam) / 2 ** self.fm_.num_qubits
        if self.shots:
            K = self.rng_.binomial(self.shots, np.clip(K, 0, 1)) / self.shots
            if symmetric:
                K = np.triu(K) + np.triu(K, 1).T
                np.fill_diagonal(K, 1.0 if not self.depol else K.diagonal())
        return K

    def kernel_matrix(self, A, B=None):
        return self.kernel_.evaluate(A) if B is None else self.kernel_.evaluate(A, B)

    def fit(self, X, y):
        warnings.filterwarnings("ignore")
        self.rng_ = np.random.default_rng(self.seed)
        self.prep_ = AnglePreprocessor(self.n_components, self.bandwidth, self.columns).fit(X)
        self.Xtr_ = self.prep_.transform(X)
        self.kernel_ = self._kernel_obj()
        K = self._noisy(self.kernel_matrix(self.Xtr_), symmetric=True)
        self.svc_ = SVC(kernel="precomputed", C=self.C).fit(K, np.asarray(y))
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, X):
        Kt = self._noisy(self.kernel_matrix(self.prep_.transform(X), self.Xtr_), symmetric=False)
        return self.svc_.decision_function(Kt)

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


class VQCClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_components: int = 4, fm_reps: int = 2, ansatz_reps: int = 2, maxiter: int = 100,
                 max_train: int = 300, bandwidth: float = 1.0, seed: int = 0, columns: tuple | None = None):
        self.columns = columns
        self.n_components = n_components
        self.fm_reps = fm_reps
        self.ansatz_reps = ansatz_reps
        self.maxiter = maxiter
        self.max_train = max_train
        self.bandwidth = bandwidth
        self.seed = seed

    def fit(self, X, y):
        warnings.filterwarnings("ignore")
        from qiskit.circuit.library import real_amplitudes
        from qiskit_machine_learning.algorithms import VQC
        from qiskit_machine_learning.optimizers import COBYLA
        from qiskit_machine_learning.utils import algorithm_globals

        algorithm_globals.random_seed = self.seed
        y = np.asarray(y)
        if self.columns is None:
            X = np.asarray(X, float)
        self.prep_ = AnglePreprocessor(self.n_components, self.bandwidth, self.columns).fit(X)
        idx = stratified_subsample(y, self.max_train, self.seed)
        self.loss_ = []
        rng = np.random.default_rng(self.seed)
        d = len(self.columns) if self.columns is not None else self.n_components
        ansatz = real_amplitudes(d, reps=self.ansatz_reps)
        self.vqc_ = VQC(feature_map=_feature_map(d, self.fm_reps, "linear"), ansatz=ansatz,
                        optimizer=COBYLA(maxiter=self.maxiter),
                        initial_point=rng.uniform(-0.1, 0.1, ansatz.num_parameters),
                        callback=lambda w, f: self.loss_.append(f))
        Xs = X.iloc[idx] if hasattr(X, "iloc") else X[idx]
        self.vqc_.fit(self.prep_.transform(Xs), y[idx])
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        if self.columns is None:
            X = np.asarray(X, float)
        return self.vqc_.predict_proba(self.prep_.transform(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


class Subsampled(BaseEstimator, ClassifierMixin):

    def __init__(self, estimator=None, max_train: int = 300, seed: int = 0):
        self.estimator = estimator
        self.max_train = max_train
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y)
        idx = stratified_subsample(y, self.max_train, self.seed)
        Xa = X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]
        self.est_ = clone(self.estimator).fit(Xa, y[idx])
        self.classes_ = self.est_.classes_
        return self

    def predict(self, X):
        return self.est_.predict(X)

    def decision_function(self, X):
        return self.est_.decision_function(X)


def stratified_subsample(y, n: int, seed: int = 0) -> np.ndarray:
    y = np.asarray(y)
    if n is None or len(y) <= n:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        ci = np.flatnonzero(y == c)
        k = int(round(n * len(ci) / len(y)))
        idx.append(rng.choice(ci, k, replace=False))
    return np.sort(np.concatenate(idx))


class ColumnSelector(BaseEstimator):
    def __init__(self, columns: tuple = ()):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X[list(self.columns)], float)


def select_logreg(columns):
    return make_pipeline(ColumnSelector(tuple(columns)), StandardScaler(), LogisticRegression(max_iter=2000))


def pca_logreg(d: int = 4):
    return make_pipeline(StandardScaler(), PCA(n_components=d, random_state=0), LogisticRegression(max_iter=2000))


def pca_rbf_svm(d: int = 4, C: float = 1.0):
    return make_pipeline(StandardScaler(), PCA(n_components=d, random_state=0), SVC(kernel="rbf", C=C, gamma="scale"))


def get_comparison_models(d: int = 4, vqc_maxiter: int = 100, max_train: int = 300, include_vqc: bool = True) -> dict:
    from .classical import get_models
    m = {
        "logreg_full": get_models()["logreg"],
        f"pca{d}_logreg": pca_logreg(d),
        f"pca{d}_rbf_svm": pca_rbf_svm(d),
        f"qsvc_d{d}": QuantumKernelSVC(n_components=d),
    }
    if include_vqc:
        m[f"vqc_d{d}_n{max_train}"] = VQCClassifier(n_components=d, maxiter=vqc_maxiter, max_train=max_train)
        m[f"pca{d}_logreg_n{max_train}"] = Subsampled(pca_logreg(d), max_train)
        m[f"qsvc_d{d}_n{max_train}"] = Subsampled(QuantumKernelSVC(n_components=d), max_train)
    return m


QMODEL_NAMES = {
    "logreg_full": "LogReg (tüm özellikler)",
    "pca4_logreg": "LogReg (PCA-4)",
    "pca4_rbf_svm": "RBF-SVM (PCA-4)",
    "qsvc_d4": "QSVC (4 qubit)",
    "vqc_d4_n300": "VQC (4 qubit, n=300)",
    "pca4_logreg_n300": "LogReg (PCA-4, n=300)",
    "qsvc_d4_n300": "QSVC (4 qubit, n=300)",
}
