# Results

English | [Türkçe](RESULTS.tr.md)

In this document we present the final results of the study. All values below were obtained from a single
evaluation on test sets that had never been used before (seed 2026), carried out after the models and
hyperparameters had been frozen.

## Experimental setup

| Dataset | Seed | Use |
|---|---|---|
| `sessions.csv` (960 sessions), `streams.csv` (48 streams of 60 sessions) | 42, 7 | Training and 5-fold cross-validation |
| `sessions_tune.csv` (480 sessions), `streams_tune.csv` (16 streams) | 999 | Hyperparameter tuning and feature selection |
| `sessions_test.csv` (960 sessions), `streams_test.csv` (48 streams) | 2026 | Final test |

We simulated the BB84 protocol with Qiskit Aer using 512 qubits per session. The channel parameters change in every
session: depolarizing p ≤ 0.06, amplitude damping γ ≤ 0.06, readout error ε ≤ 0.02. In streams the channel drifts
slowly and Eve becomes active between sessions 15 and 45. The attack types are Z/X intercept-resend, Breidbart and
basis-biased intercept-resend, with attack rates of 0.05, 0.1, 0.2 and 0.5.

We computed confidence intervals with a 1000-sample bootstrap. For streams we resampled at the stream level.
We selected the thresholds corresponding to a 5 percent false positive rate from cross-validation scores on the
training data. The test data were not used for threshold selection.

## 1. Main results

### Independent sessions

| Model | ROC-AUC [95% CI] | Balanced accuracy | TPR at FPR = 5% |
|---|---|---|---|
| QBER threshold | 0.793 [0.767, 0.820] | 0.705 | 0.442 |
| Logistic regression (v2) | 0.838 [0.812, 0.861] | 0.755 | 0.471 |
| Random forest (v2) | 0.835 [0.809, 0.858] | 0.754 | 0.479 |
| Gradient boosting (v2) | 0.811 [0.784, 0.837] | 0.732 | 0.385 |
| Logistic regression (PCA-4) | 0.838 [0.813, 0.862] | 0.756 | 0.462 |
| QSVC (PCA-4, 4 qubits) | 0.836 [0.810, 0.859] | 0.752 | 0.462 |

### Session streams

| Model | ROC-AUC [95% CI] | Balanced accuracy | TPR at FPR = 5% |
|---|---|---|---|
| QBER threshold | 0.727 [0.664, 0.791] | 0.630 | 0.284 |
| Logistic regression (v2, no context) | 0.773 [0.706, 0.840] | 0.671 | 0.316 |
| Logistic regression (v2 with context) | 0.883 [0.807, 0.944] | 0.807 | 0.676 |
| Random forest (v2 with context) | 0.891 [0.819, 0.949] | 0.814 | 0.684 |
| QSVC (4 selected features, 4 qubits) | 0.889 [0.819, 0.949] | 0.798 | 0.713 |
| CUSUM (unsupervised, h = 8) | 0.889 [0.818, 0.951] | 0.801 | 0.616 |

The test results are consistent with the cross-validation results. For example, for logistic regression on independent
sessions we obtained 0.841 in cross-validation and 0.838 on the test set; with context features on streams we obtained
0.887 in cross-validation and 0.883 on the test set.

## 2. Statistical comparisons

The ROC-AUC differences computed with a paired bootstrap are given below.

| Comparison | Difference | 95% CI | Result |
|---|---|---|---|
| Logistic regression (v2) vs. QBER threshold | +0.044 | [+0.026, +0.064] | Significant |
| Logistic regression with vs. without context | +0.110 | [+0.051, +0.165] | Significant |
| Logistic regression with context vs. QBER threshold | +0.156 | [+0.097, +0.211] | Significant |
| QSVC (PCA-4) vs. logistic regression (PCA-4) | -0.002 | [-0.006, +0.001] | Not significant |
| QSVC (4 selected) vs. logistic regression with context | +0.007 | [-0.008, +0.025] | Not significant |
| CUSUM vs. logistic regression with context | +0.007 | [-0.014, +0.030] | Not significant |

## 3. Detection limit

Detection rates on the test streams at a 5 percent false positive rate:

| Model and attack | r = 0.05 | r = 0.10 | r = 0.20 |
|---|---|---|---|
| QBER threshold, Z/X intercept-resend | 0.11 | 0.29 | 0.67 |
| Logistic regression with context, Z/X intercept-resend | 0.32 | 0.97 | 1.00 |
| Logistic regression with context, Breidbart | 0.58 | 0.95 | 0.99 |
| CUSUM, Z/X intercept-resend | 0.26 | 0.89 | 0.93 |

With a frozen threshold (h = 8), the unsupervised CUSUM raised an alarm before Eve became active in 8 percent of the
test streams. It detected all streams with attack rates of 0.2 and 0.1, with median delays of 2 and 3.5 sessions
respectively, and 60 percent of the streams with a rate of 0.05, with a median delay of 5 sessions. Without temporal
context, attacks with a rate of 0.1 or below on independent sessions could only be detected at rates between
7 and 30 percent.

## 4. Main findings

1. Eve and depolarizing noise cannot be distinguished in the statistics of a single session, because both add
   symmetric errors to the Z and X states. The AUC obtained with session-level features stays around 0.81 even as
   the block grows. When the channel parameters are known, it reaches 0.99 at 4096 qubits.
2. The missing information is the channel baseline, and past sessions provide it. Context features increased the AUC
   significantly, by 0.110. The strongest single signal is the cumulative evidence.
3. The CUSUM detector, which requires no labels, performs on par with supervised models. A practical system does not
   need labeled attack data.
4. We observed no quantum advantage. QSVC is statistically equal to classical models given the same information,
   and VQC falls behind. The quantum kernel selected during tuning lies in the region where it reduces to a classical
   kernel, and the setting selected on a noiseless simulator degrades markedly under shot noise.
5. The attack type cannot be distinguished (balanced accuracy 0.44, chance level 0.25). Z/X intercept-resend and
   Breidbart are confused with each other.
6. The key fraction known to Eve can be predicted with R² = 0.74. However, the QBER alone gives the same value.
   The additional information that the Breidbart attack obtains at the same QBER is not visible in the observable data.

## 5. Computational cost

| Model | Training time (s) | Inference time (ms/session) |
|---|---|---|
| Logistic regression | 0.01 - 0.04 | 0.001 - 0.002 |
| Random forest | 0.6 - 1.2 | 0.03 - 0.08 |
| QSVC (statevector simulation) | 3.7 - 26.8 | 3.4 - 10.2 |
| CUSUM | 0 | negligible |

On real hardware, QSVC has to run one kernel circuit with every sample in the training set for each new session.
This corresponds to about 2880 circuits per session, each requiring many measurements.

## 6. Limitations

- All results are based on simulation. We represented gate noise with an approximate global depolarizing model.
- The attack family is limited to intercept-resend variants. Photon number splitting, Trojan horse and detector
  blinding attacks are outside the scope.
- 512 qubits per session is far below the block sizes of real systems.
- With 48 test streams, the confidence intervals of the stream results remain wide.
