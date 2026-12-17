# Deep_Astro: Project Status & Engineering Log

**Current Status**: Stages 1–7 Integrated on `main` (Baseline tag: `v0.1-baseline`)  
**Repository**: [https://github.com/ShravyaRHegde/Deep_Astro](https://github.com/ShravyaRHegde/Deep_Astro)  
**Lead Researcher**: Shravya R Hegde  

---

## 1. Executive Summary of Work Completed Till Now

This document provides a complete audit of all engineering and research tasks completed through **Stage 7** of the Deep_Astro project.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                          DEEP_ASTRO WORK COMPLETED AUDIT                               │
├──────────────────────────┬─────────────────────────────┬───────────────────────────────┤
│ Foundational & Data      │ Modeling & Benchmarks       │ Robustness, Viz & Streaming   │
├──────────────────────────┼─────────────────────────────┼───────────────────────────────┤
│ [✓] System Architecture  │ [✓] Global Isolation Forest   │ [✓] End-to-End GRU Demo       │
│ [✓] Memory Safety Rules  │ [✓] Multi-Class IF (MCIF)     │ [✓] Cadence/Noise/z Stress    │
│ [✓] ZTF Dataset Cleaning │ [✓] Global & MC LOF           │ [✓] 300 DPI Stage 6 Figures   │
│ [✓] Leakage-Free Imputer │ [✓] Dynamic Thresholding (Obj1)│ [✓] Pre-Trained GRU Streaming │
│ [✓] RobustScaler & NPZ   │ [✓] 14-Class Real Benchmark   │ [✓] -30..+70d Trajectories    │
└──────────────────────────┴─────────────────────────────┴───────────────────────────────┘
```

---

## 2. Detailed Task Breakdown

### A. Environment & Architecture
- **Dependency Stack**: Installed and validated `tensorflow 2.21.0`, `keras 3.15.1`, `scikit-learn 1.8.0`, `astropy 8.0.3`, `pyerfa 2.0.1`, `astromcad 1.2.7`, `pandas 3.0.1`, `numpy 2.4.3`, `scipy 1.17.1`, and `gdown 6.5.2`.
- **System Architecture**: Published [docs/SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md), containing plain-English analogies, 6-layer architecture flowcharts, and real-time alert sequence diagrams.
- **Compute Safety Strategy**: Published [docs/DATA_STRATEGY.md](DATA_STRATEGY.md) and [docs/DATASET_SPLIT_GUIDE.md](DATASET_SPLIT_GUIDE.md) explaining why stratified subsampling preserves anomaly detection accuracy and keeps laptop RAM usage under 250 MB.

### B. Data Ingestion & Cleaning
- **Downloaded Dataset**: Acquired the official ALeRCE ZTF dataset (`93,171` training transients, `23,180` test transients).
- **Cleaning Script**: Implemented [`src/data_cleaning.py`](../src/data_cleaning.py).
  - Filtered out unclassified `Periodic-Other` contamination (`92,311` train / `22,978` test clean objects remaining).
  - Extracted 186 numerical astrophysical features ($g-r$ color evolution, variability amplitude, period harmonics).
  - Fitted median imputation exclusively on training data to prevent data leakage.
  - Applied `RobustScaler` with $[5.0, 95.0]$ interquartile range to normalize extreme astronomical variations.
  - Exported master clean Parquet files (`clean_train.parquet`, `clean_test.parquet`) and a lightweight balanced split (`stratified_train_5k.npz`, 4,363 samples, 2.6 MB).
  - Generated metadata summary in `data/processed/dataset_summary.json`.

### C. Algorithm Implementation & Benchmarking
- **Core Detectors ([`src/anomaly/detectors.py`](../src/anomaly/detectors.py))**:
  - `GlobalIsolationForest`: Single pooled forest baseline.
  - `MultiClassIsolationForest`: 12-class MCIF algorithm from Gupta et al. (2025).
  - `GlobalLOF`: Local Outlier Factor density baseline.
  - `MultiClassLOF`: Class-specific reachability density estimator.
- **Dynamic Thresholding ([`src/thresholding/adaptive.py`](../src/thresholding/adaptive.py))**:
  - `ClusterStandardizedScorer`: Standardizes raw anomaly scores against nearest cluster mean and variance ($z = \frac{\text{score} - \mu_c}{\sigma_c}$) to uncover subtle anomalies (Objective 1).
  - `EmpiricalQuantileNormalizer`: Percentile rank normalization.
- **Full 14-Class Benchmark ([`experiments/real_data_benchmark.py`](../experiments/real_data_benchmark.py))**:
  - Evaluated one-vs-rest anomaly detection across all 14 astronomical classes in Transients, Stochastic, and Periodic categories.
  - Master results saved in [`results/benchmark_all_14_classes.csv`](../results/benchmark_all_14_classes.csv).
  - Detailed findings documented in [docs/BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md).

---

## 3. Master Benchmark Results (Table 2 Extension)

| Category | Outlier Class | Global IF | Global LOF | MCIF (Paper) | MCLOF (Ours) | MCIF+Adaptive | Top Method |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Transient** | **SLSN** | 0.6593 | **0.6960** | 0.5395 | 0.6217 | 0.5262 | **Global LOF** (+13.9% over MCIF) |
| | **SNII** | **0.7804** | 0.7448 | 0.7542 | 0.5652 | 0.6997 | **Global IF** |
| | **SNIa** | 0.4032 | 0.3973 | **0.4535** | 0.4378 | 0.4455 | **MCIF** |
| | **SNIbc** | 0.5969 | 0.6226 | **0.6466** | 0.6042 | 0.6444 | **MCIF** |
| **Stochastic**| **AGN** | 0.5178 | **0.6013** | 0.5675 | 0.5570 | 0.5319 | **Global LOF** (+3.4% over MCIF) |
| | **Blazar** | 0.6277 | 0.5822 | 0.6787 | 0.5097 | **0.6850** | **MCIF + Adaptive** |
| | **CV/Nova** | **0.9521** | 0.8323 | 0.9413 | 0.8304 | 0.9472 | **Global IF** |
| | **QSO** | **0.5744** | 0.4767 | 0.5418 | 0.4647 | 0.5172 | **Global IF** |
| | **YSO** | **0.8627** | 0.6708 | 0.7336 | 0.5411 | 0.7673 | **Global IF** |
| **Periodic** | **CEP** | 0.4418 | 0.4643 | **0.6344** | 0.4503 | 0.6334 | **MCIF** |
| | **DSCT** | 0.3961 | 0.4359 | **0.4731** | 0.4080 | 0.4692 | **MCIF** |
| | **E** | 0.4980 | 0.6013 | **0.6184** | 0.5144 | 0.6142 | **MCIF** |
| | **LPV** | 0.9835 | 0.8988 | 0.9825 | 0.8666 | **0.9840** | **MCIF + Adaptive** |
| | **RRL** | 0.4594 | 0.4909 | **0.5437** | 0.3696 | 0.5265 | **MCIF** |

### D. End-to-End GRU Demo, Stage 5 Stress Testing & Stage 6 Visualizations
- **End-to-End GRU Demo ([`experiments/demo_gru.py`](../experiments/demo_gru.py))**:
  - Demonstrates padded `(N, 656, 4)` multi-passband light curves + `[extinction, redshift]` context through `build_transient_encoder` → 100D latent extraction → `MultiClassIsolationForest` → `ClusterStandardizedScorer`.
- **Stage 5 Stress Testing (Objective 3)**:
  - Unified 3D sequential & 2D tabular degradations in [`src/stress_test/degradations.py`](../src/stress_test/degradations.py).
  - Implemented dual-mode runner [`experiments/run_stress_testing.py`](../experiments/run_stress_testing.py) (`--mode real` for ZTF Parquet, `--mode gru` for Dual-Stream GRU sequential light curves & context).
  - Verified 26-row degradation sweep saved to [`results/stress_test_degradation.csv`](../results/stress_test_degradation.csv) and documented in [docs/STRESS_TEST_RESULTS.md](STRESS_TEST_RESULTS.md).
- **Stage 6 Scientific Visualizations**:
  - Implemented 300 DPI plotting utilities in [`src/visualization/plots.py`](../src/visualization/plots.py) and automated generator [`experiments/generate_figures.py`](../experiments/generate_figures.py).
  - Produced all 4 figures in `figures/` (`roc_curves_comparison.png`, `model_win_distribution.png`, `adaptive_threshold_lift.png`, `latent_umap_projection.png`) and documented them in [docs/FIGURES_GUIDE.md](FIGURES_GUIDE.md).
- **Stage 7 Real-Time Alert Stream & Pre-Trained GRU Pipeline**:
  - Implemented [`src/streaming/alert_stream.py`](../src/streaming/alert_stream.py) and [`experiments/run_realtime_stream.py`](../experiments/run_realtime_stream.py), loading `astromcad`'s `HostClassifier.h5` GRU weights (`124,942` params) and tracking 1-day anomaly score trajectories from `-30` to `+70` days.
  - Exported `1,818` trajectory rows to [`results/realtime_trajectories.csv`](../results/realtime_trajectories.csv), plotted [`figures/realtime_anomaly_trajectories.png`](../figures/realtime_anomaly_trajectories.png), and documented early-detection lead times in [docs/REALTIME_STREAMING.md](REALTIME_STREAMING.md).
- **Objective 3 Before vs. After Noise-Augmented Training Ablation**:
  - Implemented [`experiments/run_noise_augmentation.py`](../experiments/run_noise_augmentation.py) comparing clean-only GRU training vs. cadence/noise/redshift-augmented GRU training across 6 test conditions, exporting [`results/noise_augmentation_ablation.csv`](../results/noise_augmentation_ablation.csv) (lifting `MCIF+Adaptive` AUROC by `+0.4675` on `SLSN` at `40%` dropout and `+0.1983` on `Kilonova` at `100%` missing redshift).
- **Interactive Presentation Web UI (`web/`)**:
  - Built space-themed local presentation dashboard ([`web/server.py`](../web/server.py), [`web/index.html`](../web/index.html), [`web/styles.css`](../web/styles.css), [`web/app.js`](../web/app.js)) displaying interactive object light curves, feature drivers, 5-algorithm comparisons, before/after noise-augmentation results, 14-class benchmark explorer, and 300 DPI figures gallery, plus [`docs/UI_SCREENSHOTS.md`](UI_SCREENSHOTS.md).

---

## 4. Remaining Open Work (Stage 8)

1. **Stage 8: Capstone Report, Presentation Deck & Final Release**
   - Consolidate all empirical results, figures, and conclusions into `report/Deep_Astro_Final_Report.md` and `report/presentation_slides.md` for `v1.0-final`.
