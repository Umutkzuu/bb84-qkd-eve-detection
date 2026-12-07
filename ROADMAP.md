# Stages of the Study

English | [Türkçe](ROADMAP.tr.md)

In this document we summarize, for each of the six stages that make up the study, what we aimed to do,
what we did to that end, and which findings we reached.

**Research question:** Can machine learning, and quantum machine learning in particular, go beyond the classical
QBER threshold in distinguishing channel noise from a low-rate eavesdropping attack?

---

## Stage 0. Infrastructure

**Aim.** To build a software infrastructure that can simulate the BB84 protocol and an eavesdropping attack,
and that serves as the basis for the following stages.

**What we did.**
- We wrote a BB84 simulator with Qiskit and Aer that covers the Alice, Eve, channel and Bob steps. We modelled
  Eve's measure-and-resend attack without classical feed-forward by applying a basis rotation after a mid-circuit measurement.
- We added full, partial and basis-biased intercept-resend attacks and depolarizing channel noise.
- We implemented the QBER, the per-basis QBER and the Shor-Preskill secret key rate.
- We generated a first dataset and obtained preliminary results with a QBER threshold, logistic regression and random forest.

**Findings.** At fixed noise levels the QBER threshold reached an accuracy of about 90 percent. For attack rates of
10 percent and below, however, accuracy dropped to 78 percent. This difficult region is where the study focuses.

## Stage 1. Validating the simulator

**Aim.** To show that the simulator produces results consistent with theoretical expectations.

**What we did.**
- We derived the theoretical QBER as a function of the attack rate (r/4) and of the depolarizing noise (p/2),
  and compared them with simulation results.
- We examined the relationship between the QBER and the secret key rate, and the 11 percent security threshold.
- We mapped the QBER over attack rate and noise level to identify the region in which the attack cannot be
  distinguished from noise.

**Findings.** The mean deviation between simulation and theory was 0.004. A session containing only noise (p = 0.05)
and a session with lower noise and a 4 percent attack gave the same QBER (about 0.026). This showed that a QBER
threshold alone cannot separate these two cases.

## Stage 2. Realistic attack and channel models

**Aim.** To bring the model closer to real systems and to measure the performance of the QBER threshold under these conditions.

**What we did.**
- We added the Breidbart attack, which measures halfway between the Z and X bases, and defined a metric for the
  information obtained by Eve.
- We added amplitude damping and detector readout error models, applying the readout error only to Bob's measurement.
- We wrote a channel sampler in which the channel parameters change randomly in every session.
- We used the matrix product state method to prevent the simulation from slowing down for circuits with non-Clifford operations.
- We generated a new balanced dataset of 960 sessions.

**Findings.**
- The Breidbart attack produced the same QBER as the Z/X attack (25 percent) while raising Eve's bit-guessing
  accuracy from 75 percent to 85 percent. The QBER is not a measure of the leaked information.
- Amplitude damping also produced a basis asymmetry. We found that the direction of the asymmetry, not its magnitude,
  carries information.
- Under the random channel, the accuracy of the QBER threshold fell from 90 percent to 73 percent.

## Stage 3. Feature engineering, evaluation and temporal context

**Aim.** To determine how much can be gained with session-level features, to find the factor that limits performance,
and to test how this limit can be overcome.

**What we did.**
- We defined new features such as basis- and Alice-bit-conditioned error rates, Bob's bit bias and sliding-window statistics.
- We built an evaluation framework with 5-fold cross-validation, balanced accuracy, ROC-AUC and a hard-subset metric.
- We performed an upper-bound (oracle) experiment that assumes the channel parameters are known.
- We measured the effect of block size by increasing the number of qubits per session from 256 to 4096.
- We generated session streams in which the channel drifts slowly and Eve becomes active at some point. We defined
  causal context features that use only past sessions, and a CUSUM statistic.
- We examined the trade-off between false alarm rate and detection delay for an unsupervised CUSUM alarm.

**Findings.**
- A Z/X intercept-resend attack and depolarizing noise are identical in the statistics of a single session.
  The AUC obtained with session-level features remained around 0.81 even as the block grew.
- When the channel parameters were known, the AUC reached 0.99 at 4096 qubits. The missing information is the channel baseline.
- The baseline estimated from past sessions together with CUSUM raised the AUC on streams from 0.78 to 0.89.
  The most important single feature was the cumulative evidence.

## Stage 4. Quantum classifiers

**Aim.** To test with a fair protocol whether quantum machine learning offers an advantage over classical methods.

**What we did.**
- We implemented a QSVC based on a ZZ feature map fidelity kernel and a VQC with a RealAmplitudes ansatz,
  both compatible with scikit-learn.
- To make the comparison fair, we trained the classical models on the same four-dimensional input. We selected the
  hyperparameters on a separate tuning dataset, using grids of the same size for both sides. Where VQC was trained
  on 300 samples, we also reported its classical counterparts with the same data budget.
- We performed an ablation over the number of qubits, feature map depth and angle scale, and measured the
  concentration of kernel values.
- We examined the robustness of QSVC under shot noise and an approximate gate noise model.
- Instead of principal component analysis, we tried feeding four features selected on the tuning set directly to the qubits.

**Findings.**
- QSVC performed on par with classical models given the same information (0.839 versus 0.838 on sessions,
  0.892 versus 0.891 on streams). VQC fell behind (0.77 and 0.80).
- The best quantum kernel selected during tuning lay in the small-angle region where it reduces to a classical kernel.
- At large angle scales and many qubits, kernel values concentrated at zero and performance dropped.
- The four-qubit input budget was the main bottleneck. Principal component analysis reduced the AUC on streams
  from 0.887 to 0.806, and the four selected features removed this loss entirely.
- The kernel selected on a noiseless simulator dropped from an AUC of 0.839 to 0.734 with 4096 shots. A larger
  angle scale was more robust to noise (about 0.81) but remained below the classical model.

## Stage 5. Final evaluation

**Aim.** To verify on unseen data that the models and settings selected in the previous stages generalize.

**What we did.**
- We generated separate test sets of 960 sessions and 48 streams with a different seed.
- We froze the models, the hyperparameters and the thresholds corresponding to a 5 percent false positive rate.
  We selected the thresholds from cross-validation scores on the training data.
- We evaluated each model once on the test set and computed 95 percent bootstrap confidence intervals and paired differences.
- We examined detection rates by attack type and rate, attack-type classification, and a regression of the key
  fraction known to Eve.

**Findings.**
- Test results were consistent with cross-validation results (for example 0.887 versus 0.883).
- The contribution of temporal context (+0.110 AUC) was statistically significant.
- The unsupervised CUSUM (AUC 0.889) was on par with the supervised models. It detected all attacks at a rate of
  10 percent, with a median delay of 3.5 sessions.
- The difference between QSVC and the classical models was not significant.
- The attack type could not be distinguished (balanced accuracy 0.44). The leaked information remained largely a
  function of the QBER.

## Stage 6. Reporting

**Aim.** To document the study in a publishable form.

**What we did.**
- We wrote the study as two papers in IEEE conference format, in English and Turkish (`paper/`).
- We collected the results in [RESULTS.md](RESULTS.md) and the reproduction steps in [README.md](README.md),
  each in English and Turkish.

## Open work

- Validating the approximate gate noise model with an Aer noise model
- Computing a small kernel matrix on real quantum hardware
- Adding attacks such as photon number splitting (PNS) and detector blinding to the model
- Narrowing the confidence intervals with larger block sizes and more streams
