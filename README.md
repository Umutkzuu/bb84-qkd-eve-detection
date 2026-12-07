# Eavesdropper Detection in BB84 Quantum Key Distribution: Classical and Quantum Machine Learning

English | [Türkçe](README.tr.md)

This repository contains the source code, experiment scripts and results of our study on whether eavesdropping
attacks in the BB84 quantum key distribution protocol can be detected with machine learning. We simulated the
protocol with Qiskit and compared classical and quantum classifiers under the same conditions, with realistic
channel noise that changes over time.

## Summary

In the conventional approach, eavesdropping is detected by checking whether the quantum bit error rate (QBER)
exceeds a fixed threshold. The error added by a low-rate attack, however, can be too small to be distinguished
from channel noise. In this study we sought answers to the following questions:

1. Can low-rate attacks be detected better with features beyond the QBER threshold?
2. What is the fundamental factor that limits detection performance?
3. Does quantum machine learning (QSVC, VQC) offer an advantage over classical methods?

Our main results on a held-out test set are as follows:

- Within the data of a single session, a Z/X intercept-resend attack cannot be distinguished from depolarizing noise.
  The performance achievable with session-level features has an information-theoretic upper bound.
- When the channel baseline estimated from past sessions and cumulative evidence (CUSUM) are used, the ROC-AUC
  rises from 0.727 (QBER threshold) to 0.891.
- The CUSUM detector, which requires no labels (AUC 0.889), performs on par with supervised models.
- When trained with the same information and the same tuning budget, QSVC performs on par with classical models,
  while VQC falls behind. We observed no quantum advantage for this problem.

Detailed results are in [RESULTS.md](RESULTS.md), and the stages of the study are described in [ROADMAP.md](ROADMAP.md).
The English and Turkish versions of the paper are in the `paper/` folder.

## Installation

Python 3.11 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
```

## Usage

Generating the datasets:

```bash
python scripts/generate_dataset.py
python scripts/generate_stream_dataset.py
python scripts/generate_dataset.py --sessions 30 --seed 999 --output data/processed/sessions_tune.csv
python scripts/generate_stream_dataset.py --streams 16 --seed 999 --output data/processed/streams_tune.csv
python scripts/generate_dataset.py --seed 2026 --output data/processed/sessions_test.csv
python scripts/generate_stream_dataset.py --seed 2026 --output data/processed/streams_test.csv
```

Running the experiments:

```bash
python scripts/make_phase1_figures.py      # simulator validation
python scripts/make_phase2_figures.py      # attack and channel models
python scripts/run_phase3.py               # feature engineering and temporal context
python scripts/run_phase4.py               # quantum classifiers (about 1 hour)
python scripts/run_phase5.py               # final evaluation on the held-out test set
```

Simulating a single session:

```python
import sys; sys.path.insert(0, "src")
from qkd import run_bb84, InterceptResend, Channel, qber

r = run_bb84(n_qubits=1000, attack=InterceptResend(rate=0.5),
             channel=Channel(depolarizing=0.02, amp_damping=0.02, readout=0.01), seed=0)
print(qber(r))
```

## Repository structure

```
bb84-qkd-eve-detection/
├── src/
│   ├── qkd/          BB84 simulation, attack and channel models, theoretical QBER, metrics
│   ├── detection/    feature extraction, classical and quantum models, evaluation, session streams
│   └── analysis/     experiments and figures for each stage
├── scripts/          data generation and experiment scripts
├── configs/          experiment configurations
├── tests/            unit tests
├── notebooks/        stage-by-stage analysis notebooks (01-05, in Turkish)
├── results/          result tables and figures
├── paper/            paper (English and Turkish, IEEE format)
├── data/             generated datasets (not tracked)
├── README.md         this file (README.tr.md: Turkish)
├── ROADMAP.md        stages of the study (ROADMAP.tr.md: Turkish)
└── RESULTS.md        final results (RESULTS.tr.md: Turkish)
```

## Outline of the method

| Component | Description |
|---|---|
| Simulation | Qiskit Aer, 512 qubits per session. Matrix product state method for non-Clifford circuits |
| Attacks | Z/X intercept-resend, Breidbart, basis-biased intercept-resend |
| Channel | Depolarizing, amplitude damping, detector readout error. Parameters change from session to session |
| Features | QBER, basis- and bit-conditioned error rates, error-run statistics, context features based on past sessions |
| Models | QBER threshold, logistic regression, random forest, gradient boosting, CUSUM, QSVC, VQC |
| Evaluation | 5-fold (grouped for streams) cross-validation, separate tuning set, separate test set, bootstrap confidence intervals |

## Cleaning up after the project

All dependencies are installed into the `.venv` directory inside the project folder. When the work is finished,
running `deactivate` and then deleting the `.venv` folder is sufficient. The download cache can be cleared with
`pip cache purge`.

## Author

Umut Kuzu
