# Deep_Astro: Project Status Log

**Status**: Core pipeline, benchmarks, stress tests, plots, streaming, and dynamic web UI complete on `main` (`v0.1-baseline`)  
**Repository**: [https://github.com/ShravyaRHegde/Deep_Astro](https://github.com/ShravyaRHegde/Deep_Astro)  
**Author**: Shravya R Hegde

---

## 1. Completed Work Summary

### Environment & Design
* **Dependencies**: Tested with `tensorflow 2.21.0`, `keras 3.15.1`, `scikit-learn 1.8.0`, `astropy 8.0.3`, `pyerfa 2.0.1`, `astromcad 1.2.7`, `pandas 3.0.1`, `numpy 2.4.3`, `scipy 1.17.1`, and `gdown 6.5.2`.
* **Architecture & Memory Notes**: Wrote [docs/SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md), [docs/DATA_STRATEGY.md](DATA_STRATEGY.md), and [docs/DATASET_SPLIT_GUIDE.md](DATASET_SPLIT_GUIDE.md) covering the 100D encoder design, fixed test splits, and why subsampling keeps RAM under 250 MB.

### Data Cleaning
* **Source**: ALeRCE ZTF benchmark dataset (`93,171` training rows, `23,180` test rows).
* **Pipeline** ([`src/data_cleaning.py`](../src/data_cleaning.py)):
  * Dropped unclassified `Periodic-Other` rows (`92,311` train and `22,978` test clean objects left).
  * Selected 186 numeric features ($g-r$ color evolution, variability amplitude, period harmonics, stochastic DRW parameters).
  * Fitted median imputation only on the training split to avoid test leakage.
  * Scaled features with `RobustScaler` (`[5.0, 95.0]` percentile range).
  * Saved `clean_train.parquet`, `clean_test.parquet`, `stratified_train_5k.npz` (4,363 samples, 2.6 MB), and `data/processed/dataset_summary.json`.

### Anomaly Detectors & 14-Class Benchmark
* **Detectors** ([`src/anomaly/detectors.py`](../src/anomaly/detectors.py)): `GlobalIsolationForest`, `MultiClassIsolationForest` (Gupta et al., 2025), `GlobalLOF`, and `MultiClassLOF`.
* **Adaptive Thresholding** ([`src/thresholding/adaptive.py`](../src/thresholding/adaptive.py)): `ClusterStandardizedScorer` ($z = \frac{\text{score} - \mu_c}{\sigma_c}$) and `EmpiricalQuantileNormalizer`.
* **14-Class Real Benchmark** ([`experiments/real_data_benchmark.py`](../experiments/real_data_benchmark.py)): Evaluated one-vs-rest detection across 14 Transient, Stochastic, and Periodic classes; saved to [`results/benchmark_all_14_classes.csv`](../results/benchmark_all_14_classes.csv) and analyzed in [docs/BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md).

---

## 2. 14-Class Benchmark Results (Mean / Class AUROC)

| Category | Outlier Class | Global IF | Global LOF | MCIF (Paper) | MCLOF (Ours) | MCIF+Adaptive | Top Method |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Transient** | **SLSN** | 0.6593 | **0.6960** | 0.5395 | 0.6217 | 0.5262 | **Global LOF** |
| | **SNII** | **0.7804** | 0.7448 | 0.7542 | 0.5652 | 0.6997 | **Global IF** |
| | **SNIa** | 0.4032 | 0.3973 | **0.4535** | 0.4378 | 0.4455 | **MCIF** |
| | **SNIbc** | 0.5969 | 0.6226 | **0.6466** | 0.6042 | 0.6444 | **MCIF** |
| **Stochastic**| **AGN** | 0.5178 | **0.6013** | 0.5675 | 0.5570 | 0.5319 | **Global LOF** |
| | **Blazar** | 0.6277 | 0.5822 | 0.6787 | 0.5097 | **0.6850** | **MCIF + Adaptive** |
| | **CV/Nova** | **0.9521** | 0.8323 | 0.9413 | 0.8304 | 0.9472 | **Global IF** |
| | **QSO** | **0.5744** | 0.4767 | 0.5418 | 0.4647 | 0.5172 | **Global IF** |
| | **YSO** | **0.8627** | 0.6708 | 0.7336 | 0.5411 | 0.7673 | **Global IF** |
| **Periodic** | **CEP** | 0.4418 | 0.4643 | **0.6344** | 0.4503 | 0.6334 | **MCIF** |
| | **DSCT** | 0.3961 | 0.4359 | **0.4731** | 0.4080 | 0.4692 | **MCIF** |
| | **E** | 0.4980 | 0.6013 | **0.6184** | 0.5144 | 0.6142 | **MCIF** |
| | **LPV** | 0.9835 | 0.8988 | 0.9825 | 0.8666 | **0.9840** | **MCIF + Adaptive** |
| | **RRL** | 0.4594 | 0.4909 | **0.5437** | 0.3696 | 0.5265 | **MCIF** |

### GRU Pipeline, Stress Tests, Plots, Streaming & Web UI
* **GRU + MCIF Demo** ([`experiments/demo_gru.py`](../experiments/demo_gru.py)): Padded `(N, 656, 4)` light curves + `[extinction, redshift]` context through `build_transient_encoder`, 100D latent features, `MultiClassIsolationForest`, and `ClusterStandardizedScorer`.
* **Stress Testing** ([`src/stress_test/degradations.py`](../src/stress_test/degradations.py), [`experiments/run_stress_testing.py`](../experiments/run_stress_testing.py)): Supports `--mode real` (ZTF Parquet) and `--mode gru` (sequential curves). Verified 26-row sweep in [`results/stress_test_degradation.csv`](../results/stress_test_degradation.csv) and [docs/STRESS_TEST_RESULTS.md](STRESS_TEST_RESULTS.md).
* **Noise-Augmented GRU Ablation** ([`experiments/run_noise_augmentation.py`](../experiments/run_noise_augmentation.py)): Compares clean-only GRU training vs. `45%` dropout + `2.2x` noise + `50%` missing redshift training in [`results/noise_augmentation_ablation.csv`](../results/noise_augmentation_ablation.csv) (`+0.4675` AUROC gain on `SLSN` at `40%` dropout and `+0.1983` on `Kilonova` at `100%` missing redshift).
* **Figures** ([`src/visualization/plots.py`](../src/visualization/plots.py), [`experiments/generate_figures.py`](../experiments/generate_figures.py)): Saved 300 DPI plots in `figures/` (`roc_curves_comparison.png`, `model_win_distribution.png`, `adaptive_threshold_lift.png`, `latent_umap_projection.png`), notes in [docs/FIGURES_GUIDE.md](FIGURES_GUIDE.md).
* **Real-Time Alert Stream** ([`src/streaming/alert_stream.py`](../src/streaming/alert_stream.py), [`experiments/run_realtime_stream.py`](../experiments/run_realtime_stream.py)): Loads `astromcad`'s `HostClassifier.h5` weights (`124,942` params) and runs daily checks from `-30` to `+70` days (`1,818` trajectory rows in [`results/realtime_trajectories.csv`](../results/realtime_trajectories.csv), plot in [`figures/realtime_anomaly_trajectories.png`](../figures/realtime_anomaly_trajectories.png), write-up in [docs/REALTIME_STREAMING.md](REALTIME_STREAMING.md)).
* **Dynamic Web App** (`web/`): [`web/server.py`](../web/server.py), [`web/live_engine.py`](../web/live_engine.py), [`web/index.html`](../web/index.html), [`web/styles.css`](../web/styles.css), and [`web/app.js`](../web/app.js), plus empty [`docs/UI_SCREENSHOTS.md`](UI_SCREENSHOTS.md) reserved for screenshots.

---

## 3. Remaining Work

* **Final Written Report**: Pull the benchmark CSVs, figures, and notes together into `report/Deep_Astro_Final_Report.md`.
