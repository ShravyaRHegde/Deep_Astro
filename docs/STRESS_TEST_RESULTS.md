# Stage 5: Observational Stress-Testing Results (Objective 3)

## Summary

This document reports the verified Stage 5 stress-testing results produced by [`experiments/run_stress_testing.py`](../experiments/run_stress_testing.py) and saved to [`results/stress_test_degradation.csv`](../results/stress_test_degradation.csv).

| Experiment | What It Simulates | Levels Tested |
| :--- | :--- | :--- |
| **Cadence Dropout** | Cloudy nights / lunar gaps / missed epochs | `20%`, `40%`, `60%`, `80%` |
| **Photometric Noise** | Elevated detector noise / poor seeing | `x1.5`, `x2.0`, `x3.0` |
| **Redshift Degradation** | Photometric-only redshift (`photo_z`) or missing host `z` (`no_z`) | `photo_z`, `25%`, `50%`, `75%`, `100%` missing |

---

## Experimental Setup (`gru_sequential` Mode)

* **Encoder**: Dual-Stream GRU (`src/models/encoder.py`, 100D latent space) trained on 3 common transient classes (`SNIa`, `SNII`, `SNIbc`, 80 train / 25 val per class) and evaluated against unseen anomalies (`SLSN`, `Kilonova`, 20 test events each vs. 120 normal test events).
* **Detectors**: `Global IF`, `Global LOF`, `MCIF`, `MCLOF`, and `MCIF + Adaptive` (`ClusterStandardizedScorer`), pre-fitted on clean latent embeddings to simulate a deployed survey monitor.
* *(Note: When `data/processed/clean_train.parquet` and `clean_test.parquet` are present locally, `run_stress_testing.py` defaults to `--mode real` to evaluate tabular ZTF degradations across `SLSN`, `SNII`, `SNIa`, and `SNIbc`.)*

---

## Baseline Performance (Clean Light Curves & Exact Redshift)

| Anomaly Class | Global IF | Global LOF | MCIF | MCLOF | MCIF+Adapt | Best Model |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SLSN** | 0.9892 | 0.9904 | 0.9867 | **0.9917** | 0.8288 | **MCLOF** |
| **Kilonova** | 0.5100 | 0.8504 | 0.7117 | 0.7358 | **0.8712** | **MCIF+Adapt** |

---

## Experiment A: Cadence Dropout (20% – 80%)

| Dropout Level | Class | Global IF | Global LOF | MCIF | MCLOF | MCIF+Adapt | Best (Delta vs. Baseline) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **20%** | SLSN | 0.9279 | 0.9379 | 0.9321 | **0.9400** | 0.5629 | MCLOF (-0.0517) |
| **20%** | Kilonova | 0.4771 | 0.6838 | 0.6012 | 0.5317 | **0.7779** | MCIF+Adapt (-0.0933) |
| **40%** | SLSN | 0.4950 | 0.5413 | 0.4721 | **0.5579** | 0.2138 | MCLOF (-0.4338) |
| **40%** | Kilonova | 0.3842 | 0.4483 | 0.4402 | 0.4100 | **0.8027** | MCIF+Adapt (-0.0685) |
| **60%** | SLSN | 0.2329 | 0.3246 | 0.2165 | **0.3471** | 0.2094 | MCLOF (-0.6446) |
| **60%** | Kilonova | 0.5258 | 0.4575 | 0.5450 | 0.4442 | **0.7167** | MCIF+Adapt (-0.1546) |
| **80%** | SLSN | 0.3121 | **0.3883** | 0.3446 | **0.3883** | 0.3446 | Global LOF (-0.6033) |
| **80%** | Kilonova | **0.7613** | 0.5988 | 0.5973 | 0.5804 | 0.6106 | Global IF (-0.1100) |

**Key Findings:**
* Severe cadence loss (`>= 40%`) sharply degrades `SLSN` separability across all detectors (from `0.9917` down to `0.3471` at `60%`).
* For narrow, fast-evolving `Kilonova` flares, `MCIF+Adapt` retains strong separability up through `60%` dropout (`0.7167` vs. `0.5450` raw MCIF).

---

## Experiment B: Photometric Noise Escalation (x1.5 – x3.0)

| Noise Scale | Class | Global IF | Global LOF | MCIF | MCLOF | MCIF+Adapt | Best (Delta vs. Baseline) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **x1.5** | SLSN | **0.9854** | 0.9821 | 0.9788 | 0.9838 | 0.8113 | Global IF (-0.0063) |
| **x1.5** | Kilonova | 0.4800 | 0.7842 | 0.6383 | 0.7196 | **0.8296** | MCIF+Adapt (-0.0417) |
| **x2.0** | SLSN | **0.9592** | 0.9404 | 0.9392 | 0.9433 | 0.7608 | Global IF (-0.0325) |
| **x2.0** | Kilonova | 0.5112 | 0.6338 | 0.5563 | 0.5758 | **0.7754** | MCIF+Adapt (-0.0958) |
| **x3.0** | SLSN | 0.7906 | 0.8413 | 0.8104 | **0.8467** | 0.6125 | MCLOF (-0.1450) |
| **x3.0** | Kilonova | 0.4567 | 0.5663 | 0.4950 | 0.5563 | **0.7533** | MCIF+Adapt (-0.1179) |

**Key Findings:**
* Moderate noise (`x1.5`, `x2.0`) causes minimal degradation on `SLSN` (`0.9592` AUROC with Global IF), while `x3.0` noise drops best AUROC by `-0.1450`.
* `MCIF+Adapt` consistently outperforms all other detectors on `Kilonova` across every noise level (`0.8296` -> `0.7754` -> `0.7533`).

---

## Experiment C: Host Redshift Degradation

| Redshift Condition | Class | Global IF | Global LOF | MCIF | MCLOF | MCIF+Adapt | Best (Delta vs. Baseline) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **photo_z** (`0.05*(1+z)`) | SLSN | **0.9900** | 0.9858 | 0.9858 | 0.9883 | 0.8088 | Global IF (-0.0017) |
| **photo_z** (`0.05*(1+z)`) | Kilonova | 0.4533 | 0.7679 | 0.6438 | 0.6896 | **0.8246** | MCIF+Adapt (-0.0467) |
| **25% missing** | SLSN | 0.9879 | 0.9842 | 0.9846 | **0.9883** | 0.8079 | MCLOF (-0.0033) |
| **25% missing** | Kilonova | 0.4896 | 0.8158 | 0.6946 | 0.7300 | **0.8350** | MCIF+Adapt (-0.0362) |
| **50% missing** | SLSN | **0.9904** | 0.9750 | 0.9858 | 0.9854 | 0.7942 | Global IF (-0.0013) |
| **50% missing** | Kilonova | 0.4579 | 0.7879 | 0.6817 | 0.7338 | **0.8046** | MCIF+Adapt (-0.0667) |
| **75% missing** | SLSN | **0.9900** | 0.9454 | 0.9858 | 0.9629 | 0.8100 | Global IF (-0.0017) |
| **75% missing** | Kilonova | 0.4638 | **0.8367** | 0.6883 | 0.7662 | 0.8050 | Global LOF (-0.0346) |
| **100% missing** | SLSN | **0.9888** | 0.9346 | 0.9850 | 0.9575 | 0.7583 | Global IF (-0.0029) |
| **100% missing** | Kilonova | 0.4542 | **0.8538** | 0.6913 | 0.7679 | 0.7950 | Global LOF (-0.0175) |

**Key Findings:**
* The sequential light-curve branch compensates strongly when host redshift is unavailable: `SLSN` AUROC remains `0.9888` even at `100%` missing redshift, and `Kilonova` retains `0.8538` with `Global LOF` and `0.7950` with `MCIF+Adapt`.

---

## Experiment D: Before vs. After Noise-Augmented GRU Training (Objective 3 Mitigation)

To test whether training-time robustness augmentation recovers performance under degraded alert streams, [`experiments/run_noise_augmentation.py`](../experiments/run_noise_augmentation.py) compares a clean-only GRU (**Before**) against a GRU trained with `45%` cadence dropout, `2.2x` photometric noise, and `50%` missing host redshift (**After**). Full metrics are saved in [`results/noise_augmentation_ablation.csv`](../results/noise_augmentation_ablation.csv).

| Test Condition | Anomaly Class | Before (MCIF+Adapt) | After (MCIF+Adapt) | Lift (`MCIF+Adapt`) | Before (Best) | After (Best) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Clean Baseline** | SLSN | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 |
| **Clean Baseline** | Kilonova | 0.7704 | **0.8696** | **+0.0992** | 0.8038 | **0.9167** |
| **40% Cadence Dropout** | SLSN | 0.5138 | **0.9813** | **+0.4675** | 0.7383 | **1.0000** |
| **40% Cadence Dropout** | Kilonova | 0.3429 | **0.5038** | **+0.1608** | 0.3538 | **0.8258** |
| **60% Cadence Dropout** | SLSN | 0.2313 | **0.6554** | **+0.4242** | 0.3538 | **0.9342** |
| **60% Cadence Dropout** | Kilonova | 0.4448 | 0.3367 | -0.1081 | 0.4469 | **0.5229** |
| **2.0x Photometric Noise** | SLSN | 0.9738 | **1.0000** | **+0.0263** | 0.9983 | **1.0000** |
| **2.0x Photometric Noise** | Kilonova | 0.5613 | **0.6996** | **+0.1383** | 0.6846 | **0.7529** |
| **3.0x Photometric Noise** | SLSN | 0.8163 | **0.9313** | **+0.1150** | 0.9350 | 0.9313 |
| **3.0x Photometric Noise** | Kilonova | 0.4679 | **0.5400** | **+0.0721** | 0.5354 | **0.5400** |
| **100% Missing Redshift** | SLSN | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 |
| **100% Missing Redshift** | Kilonova | 0.6450 | **0.8433** | **+0.1983** | 0.7658 | **0.9063** |

---

## How to Reproduce

```bash
# Automatic mode (uses real ZTF Parquet if available, otherwise Dual-Stream GRU sequential mode)
python experiments/run_stress_testing.py

# Explicit Dual-Stream GRU sequential stress test
python experiments/run_stress_testing.py --mode gru

# Explicit real ZTF tabular stress test (requires data/processed/clean_train.parquet & clean_test.parquet)
python experiments/run_stress_testing.py --mode real

# Before vs. after noise-augmented training ablation
python experiments/run_noise_augmentation.py
```
