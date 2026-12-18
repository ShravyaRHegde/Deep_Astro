# Deep_Astro: Real-Time Anomaly Detection for Astronomical Transients

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-TensorFlow%20%2F%20Keras%20%7C%20Scikit--Learn-orange.svg)](https://keras.io/)
[![Survey Target](https://img.shields.io/badge/Survey%20Target-ZTF%20%7C%20Rubin%20LSST-purple.svg)](https://www.lsst.org/)
[![Release Baseline](https://img.shields.io/badge/Release-v0.1--baseline-success.svg)](https://github.com/ShravyaRHegde/Deep_Astro/releases/tag/v0.1-baseline)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Project Summary

| Component | What Was Built | Key Files |
| :--- | :--- | :--- |
| **Architecture & Experiment Plan** | Pipeline design, memory limits, and train/test split rules | [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md), [docs/DATA_STRATEGY.md](docs/DATA_STRATEGY.md), [docs/DATASET_SPLIT_GUIDE.md](docs/DATASET_SPLIT_GUIDE.md) |
| **Data Cleaning** | ZTF ALeRCE filtering (`92,311` train / `22,978` test objects), median imputation, RobustScaler | `src/data_cleaning.py`, `data/processed/dataset_summary.json` |
| **Detectors & Thresholding** | Global IF, MCIF, Global LOF, MCLOF, plus per-cluster z-score and quantile normalization | `src/anomaly/detectors.py`, `src/thresholding/adaptive.py` |
| **Benchmarks & GRU Pipeline** | 14-class ZTF real-data evaluation and Dual-Stream GRU + MCIF demo | `results/benchmark_all_14_classes.csv`, `experiments/demo_gru.py`, [docs/BENCHMARK_RESULTS.md](docs/BENCHMARK_RESULTS.md) |
| **Stress Testing & Augmentation** | Cadence dropout (`20–80%`), flux noise (`x1.5–x3.0`), redshift removal, and noise-augmented training | `src/stress_test/degradations.py`, `experiments/run_stress_testing.py`, `experiments/run_noise_augmentation.py`, [docs/STRESS_TEST_RESULTS.md](docs/STRESS_TEST_RESULTS.md) |
| **Figures & Streaming** | 300 DPI plots and `-30` to `+70`d alert stream using `HostClassifier.h5` | `src/visualization/plots.py`, `src/streaming/alert_stream.py`, `experiments/run_realtime_stream.py`, [docs/REALTIME_STREAMING.md](docs/REALTIME_STREAMING.md) |
| **Interactive Web App** | Local dashboard with live GRU + MCIF simulations, light-curve playback, and benchmark tables | `web/server.py`, `web/live_engine.py`, `web/index.html`, `web/app.js` |

See [STAGES.md](STAGES.md) and [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) for the milestone breakdown and audit log.

---

## 1. Overview

Wide-field sky surveys like the **Zwicky Transient Facility (ZTF)** and the **Vera C. Rubin Observatory's LSST** produce far more transient alerts each night than astronomers can check by hand (Rubin LSST is expected to issue roughly **10 million alerts per night**).

Most survey pipelines rely on supervised classifiers trained on known categories such as Type Ia supernovae. Because those models only pick from a fixed set of labels, genuinely rare or unexpected explosions get forced into the nearest standard class and can fade before anyone schedules a follow-up spectrum.

**Deep_Astro** takes the opposite approach. It feeds multi-band light curves through a recurrent encoder to get a 100-number summary vector, then checks each new event against per-class normality boundaries so unusual transients stand out early, ideally before peak brightness.

---

## 2. Base Paper

This project builds on **Gupta, Muthukrishna & Lochner (2025)** (*RAS Techniques and Instruments*, Oxford University Press, [DOI: 10.1093/rasti/rzae054](https://doi.org/10.1093/rasti/rzae054)).

Their pipeline has two parts:
1. **Classifier-to-Encoder Repurposing**: A recurrent neural network (2 GRU layers) is trained to classify 12 common transient classes. Removing the final softmax layer leaves a 100-unit dense layer that serves as a compact feature embedding.
2. **Multi-Class Isolation Forest (MCIF)**: Instead of fitting one Isolation Forest over all classes combined (which mistakenly flags distinct common classes like SLSN-I and AGN as outliers), MCIF trains **one Isolation Forest per known class** and takes the lowest anomaly score across them:
   $$A(z_s) = \min_{\forall c} \left( -I_c(z_s) \right)$$
   If an object looks normal for *any* known class, its minimum score stays low. If it looks unusual to *every* known class, it gets flagged.

---

## 3. What We Added (Three Project Objectives)

### 1. Per-Cluster Adaptive Thresholds
In Gupta et al. (2025), a single global cutoff $\tau$ is applied to all events. That catches bright outliers like Kilonovae (scores around $+0.08$), while fainter **Calcium-Rich Transients (CaRTs)** sit near $-0.05$, right next to normal core-collapse supernovae ($-0.07$). Lowering a single cutoff enough to catch CaRTs brings along too many false positives.

To put tight and spread-out clusters on the same scale, we standardize each score using the mean and standard deviation (or empirical percentile) of its closest known class:
$$\tau(c) = \mu_c + k \cdot \sigma_c \quad \text{or} \quad S_c(z_s) = \hat{F}_c(-I_c(z_s))$$

### 2. Comparing MCIF Against Other Anomaly Detectors
Isolation Forests make axis-aligned tree splits, which can struggle when clusters are curved or vary in density. We test **MCIF** side by side against a single **Global Isolation Forest**, **Global Local Outlier Factor (LOF)**, and **Multi-Class LOF (MCLOF)** on the exact same train/validation/test splits.

### 3. Stress-Testing Under Missing Nights, Noise, and Missing Redshift
Over 95% of live telescope alerts arrive without a spectroscopic host redshift, and clouds or telescope downtime regularly drop nights from a light curve. We measure how much accuracy drops under `20%–80%` random cadence dropouts, scaled Gaussian flux noise ($\alpha = 1.0–3.0$), and missing or noisy redshifts, then test whether training the GRU with simulated dropouts and noise recovers lost performance.

---

## 4. System Architecture

```mermaid
flowchart TD
    subgraph Data Layer
        A1[Multi-Passband Light Curve f, ε, t, λ] --> B1[Preprocessing & Scaled Inputs]
        A2[Contextual Extinction & Host Redshift] --> B1
    end

    subgraph Feature Encoder
        B1 --> C1[Masking Layer NT=656]
        C1 --> C2[2x GRU Layers 100 Units]
        C2 --> C3[Dense Projection 100 Neurons]
        B1 --> C4[Context Dense 10 Neurons]
        C3 --> C5[Concatenate Stream 110D]
        C4 --> C5
        C5 --> C6[Penultimate Layer: 100D Latent Space zs]
    end

    subgraph Anomaly Detection Engines
        C6 --> D1[Global Isolation Forest]
        C6 --> D2[Multi-Class Isolation Forest MCIF]
        C6 --> D3[Global Local Outlier Factor LOF]
        C6 --> D4[Multi-Class LOF MCLOF]
    end

    subgraph Decision & Scoring Module
        D1 --> E1[Global Thresholding τ]
        D2 --> E2[Dynamic / Class-Standardized Scoring]
        D3 --> E1
        D4 --> E2
        E2 --> F1[Ranked Alert Queue: Top 2000 Follow-Up Priority]
    end
```

---

## 5. Keeping Experiments Lightweight on a Laptop

Light-curve catalogs can easily contain tens of thousands of time series, which would quickly run a laptop out of memory if processed naively. Three choices keep everything under ~300 MB of RAM:

1. **100D Latent Compression**: Each raw padded curve ($656 \times 4$ floats) is compressed by the GRU into 100 numbers ($z_s \in \mathbb{R}^{100}$). Storing 20,000 events in 100D takes less than 8 MB of RAM.
2. **Tree Subsampling**: Isolation Forests actually perform *better* on moderate subsamples (e.g., 256 to 512 points per tree, as shown by Liu et al., 2008) because huge sample sizes cause swamping and masking around outliers.
3. **Stratified Splits**: Keeping the realistic survey ratio (12,040 common transients to 54 rare anomalies, ~223:1) gives reliable evaluation statistics without loading massive arrays at once.

See [docs/DATA_STRATEGY.md](docs/DATA_STRATEGY.md) for more detail.

---

## 6. Repository Layout

```text
Deep_Astro/
├── .gitignore
├── README.md
├── STAGES.md
├── requirements.txt
│
├── docs/
│   ├── ARCHITECTURE.md                 # Model and scoring math
│   ├── SYSTEM_ARCHITECTURE.md          # End-to-end dataflow walkthrough
│   ├── EXPERIMENT_DESIGN.md            # Evaluation setup for the 3 objectives
│   ├── DATA_STRATEGY.md                # Subsampling and memory budget notes
│   ├── DATASET_SPLIT_GUIDE.md          # Fixed train/val/test split rules
│   ├── BENCHMARK_RESULTS.md            # 14-class ZTF real-data results
│   ├── STRESS_TEST_RESULTS.md          # Cadence, noise, redshift, and ablation runs
│   ├── FIGURES_GUIDE.md                # Notes on the 300 DPI plots
│   ├── REALTIME_STREAMING.md           # Daily -30 to +70d streaming results
│   ├── UI_SCREENSHOTS.md               # Empty doc reserved for UI screenshots
│   └── PROJECT_STATUS.md               # Detailed completion checklist
│
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py                # ZTF filtering, median imputation, RobustScaler
│   ├── models/encoder.py               # Dual-Stream GRU encoder
│   ├── anomaly/detectors.py            # Global IF, MCIF, Global LOF, MCLOF
│   ├── thresholding/adaptive.py        # ClusterStandardizedScorer & EmpiricalQuantileNormalizer
│   ├── stress_test/degradations.py     # 3D sequence & 2D tabular degradation helpers
│   ├── streaming/alert_stream.py       # Real-time day-by-day alert stream & HostClassifier loader
│   ├── visualization/plots.py          # 300 DPI plotting functions
│   └── evaluation/metrics.py           # AUROC, AUCPR, Recall @ Top-K
│
├── experiments/
│   ├── run_benchmark.py                # Fast synthetic benchmark
│   ├── real_data_benchmark.py          # 14-class ZTF benchmark
│   ├── demo_gru.py                     # End-to-end Dual-Stream GRU + MCIF demo
│   ├── run_stress_testing.py           # Cadence/noise/redshift stress sweeps
│   ├── run_noise_augmentation.py       # Clean vs. noise-augmented GRU comparison
│   ├── generate_figures.py             # Generates the 300 DPI figures
│   └── run_realtime_stream.py          # Runs -30 to +70d alert stream & exports CSV/plot
│
├── web/
│   ├── server.py                       # Local HTTP server & JSON endpoints
│   ├── live_engine.py                  # Live GRU + MCIF what-if simulation backend
│   ├── index.html                      # Dashboard layout
│   ├── styles.css                      # Styling
│   └── app.js                          # Interactive SVG charts & live controls
│
├── results/
│   ├── benchmark_all_14_classes.csv
│   ├── benchmark_transient.csv
│   ├── stress_test_degradation.csv
│   ├── noise_augmentation_ablation.csv
│   └── realtime_trajectories.csv
│
├── figures/
│   ├── roc_curves_comparison.png
│   ├── model_win_distribution.png
│   ├── adaptive_threshold_lift.png
│   ├── latent_umap_projection.png
│   └── realtime_anomaly_trajectories.png
│
└── data/
    ├── README.md
    └── processed/
        └── dataset_summary.json
```

---

## 7. Quickstart

### Prerequisites
* Python 3.10, 3.11, or 3.12
* Git

### Setup
```bash
git clone https://github.com/ShravyaRHegde/Deep_Astro.git
cd Deep_Astro

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### Running the Scripts

1. **Fast Synthetic Benchmark**:
```bash
python experiments/run_benchmark.py
```

2. **Full 14-Class ZTF Benchmark**:
```bash
python experiments/real_data_benchmark.py
```

3. **End-to-End Dual-Stream GRU + MCIF Demo**:
```bash
python experiments/demo_gru.py
```

4. **Observational Stress Tests (`--mode real` or `--mode gru`)**:
```bash
python experiments/run_stress_testing.py
```
Saves results to `results/stress_test_degradation.csv` (see [docs/STRESS_TEST_RESULTS.md](docs/STRESS_TEST_RESULTS.md)).

5. **Before vs. After Noise-Augmented GRU Comparison**:
```bash
python experiments/run_noise_augmentation.py
```
Exports metrics to `results/noise_augmentation_ablation.csv`.

6. **Generate 300 DPI Figures**:
```bash
python experiments/generate_figures.py
```

7. **Real-Time Alert Stream (`-30` to `+70` days)**:
```bash
python experiments/run_realtime_stream.py
```
Loads `astromcad`'s `HostClassifier.h5` weights, saves trajectories to `results/realtime_trajectories.csv`, and plots `figures/realtime_anomaly_trajectories.png`.

8. **Launch the Web Dashboard**:
```bash
python web/server.py
```
Open `http://127.0.0.1:8050` in your browser to inspect light curves, run live GRU + MCIF stress tests, and browse the benchmark tables and figures.

#### Sample 14-Class Benchmark Summary (Mean AUROC):
```text
Mean AUROC across all 14 classes:
  • Global Isolation Forest: 0.6252
  • Global LOF:              0.6082
  • MCIF (Paper Baseline):   0.6506 (Highest overall mean)
  • MCLOF:                   0.5529
  • MCIF + Adaptive:         0.6423

Win distribution across 14 classes:
  • MCIF (Paper):            6 wins (SNIa, SNIbc, CEP, DSCT, E, RRL)
  • Global IF:               4 wins (SNII, CV/Nova, QSO, YSO)
  • Global LOF:              2 wins (SLSN, AGN)
  • MCIF + Adaptive:         2 wins (Blazar, LPV)
```
Full table in `results/benchmark_all_14_classes.csv` and [docs/BENCHMARK_RESULTS.md](docs/BENCHMARK_RESULTS.md).

---

## 8. Transient Classes Covered

| Category | Class Name | Physical Origin | Role in Pipeline |
| :--- | :--- | :--- | :--- |
| **Common (In-Distribution)** | SNIa, SNIa-91bg, SNIax | White dwarf thermonuclear explosions | Training & Cluster Baseline |
| | SNIb, SNIc, SNIc-BL | Stripped core-collapse supernovae | Training & Cluster Baseline |
| | SNII, SNIIn, SNIIb | Hydrogen-rich core-collapse SNe | Training & Cluster Baseline |
| | TDE | Tidal Disruption Events (black hole flare) | Training & Cluster Baseline |
| | SLSN-I | Superluminous Supernovae Type I | Training & Cluster Baseline |
| | AGN | Active Galactic Nuclei variability | Training & Cluster Baseline |
| **Rare (Out-of-Distribution)** | **KN (Kilonova)** | Binary neutron star mergers | Unseen Test Target |
| | **PISN** | Pair-Instability Supernovae | Unseen Test Target |
| | **ILOT** | Intermediate Luminosity Optical Transients | Unseen Test Target |
| | **uLens-BSR** | Binary stellar microlensing | Unseen Test Target |
| | **CaRT** | Calcium-Rich Transients | Unseen Test Target (Subtle) |

---

## 9. Credits & References

* **Project**: Capstone Project in Time-Domain Astrophysics & Machine Learning
* **Author**: Shravya R Hegde ([@ShravyaRHegde](https://github.com/ShravyaRHegde))
* **Base Paper**:
  > Gupta, R., Muthukrishna, D., & Lochner, M. (2025). *A classifier-based approach to multiclass anomaly detection for astronomical transients.* **RAS Techniques and Instruments (RASTI)**, 4(1), 1–20. https://doi.org/10.1093/rasti/rzae054

---

## 10. License
Released under the [MIT License](LICENSE).
