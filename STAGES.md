# Deep_Astro: Development Milestones

This file tracks each milestone completed on `main` and what remains for final submission.

---

## 1. Progress Summary

* **Done on `main`**:
  * Architecture notes, split rules, and compute limits
  * Environment & dependency setup (`requirements.txt`)
  * ZTF dataset cleaning & preprocessing (`src/data_cleaning.py`)
  * Anomaly detectors, adaptive thresholding & 14-class benchmark
  * Dual-Stream GRU + MCIF + Adaptive end-to-end demo
  * Observational stress tests & noise-augmented GRU comparison
  * 300 DPI plots (`figures/`)
  * Real-time `-30` to `+70`d alert stream (`HostClassifier.h5`)
  * Local interactive web dashboard (`web/`)
* **Remaining**:
  * Final written capstone report (`report/`)

---

## 2. Completed Milestones

### Architecture & Experiment Notes
* [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md): End-to-end pipeline overview, intuition, and alert flow diagram.
* [docs/DATA_STRATEGY.md](docs/DATA_STRATEGY.md): Why Isolation Forests benefit from moderate subsampling and how latent compression keeps RAM under ~250 MB.
* [docs/DATASET_SPLIT_GUIDE.md](docs/DATASET_SPLIT_GUIDE.md): Rules for keeping train/val/test splits identical across detectors.
* [docs/EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md): Evaluation setup for the three project objectives.

### Environment Setup
* Tested with Python 3.12, TensorFlow 2.21, Keras 3.15, Scikit-learn 1.8, Astropy 8.0, PyERFA, Astromcad 1.2.7, Pandas 3.0, NumPy 2.4, SciPy 1.17, and Gdown.
* Dependencies pinned in [`requirements.txt`](requirements.txt); data/cache exclusions set in [`.gitignore`](.gitignore).

### Data Ingestion & Cleaning
* Downloaded the ALeRCE ZTF benchmark dataset (`93,171` training / `23,180` test transients).
* Built [`src/data_cleaning.py`](src/data_cleaning.py):
  * Dropped unclassified `Periodic-Other` rows (`92,311` train / `22,978` test clean objects left).
  * Selected 186 numeric features and fitted median imputation only on the training split.
  * Scaled features using `RobustScaler` with $[5.0, 95.0]$ percentile bounds.
  * Saved cleaned Parquet files (`clean_train.parquet`, `clean_test.parquet`), a smaller balanced subset (`stratified_train_5k.npz`, 4,363 samples, 2.6 MB), and `data/processed/dataset_summary.json`.

### Anomaly Detectors & 14-Class Benchmark
* Implemented 4 detectors in [`src/anomaly/detectors.py`](src/anomaly/detectors.py): Global IF, MCIF, Global LOF, and MCLOF.
* Implemented class-calibrated scoring in [`src/thresholding/adaptive.py`](src/thresholding/adaptive.py): `ClusterStandardizedScorer` and `EmpiricalQuantileNormalizer`.
* Ran the 14-class one-vs-rest evaluation in [`experiments/real_data_benchmark.py`](experiments/real_data_benchmark.py) and saved [`results/benchmark_all_14_classes.csv`](results/benchmark_all_14_classes.csv) ([docs/BENCHMARK_RESULTS.md](docs/BENCHMARK_RESULTS.md)).

### Dual-Stream GRU + MCIF Demo
* Built [`experiments/demo_gru.py`](experiments/demo_gru.py) wiring [`src/models/encoder.py`](src/models/encoder.py) (`(N, 656, 4)` light curves + `[extinction, redshift]` context) into `MultiClassIsolationForest` and `ClusterStandardizedScorer`.

### Observational Stress Testing & Noise Augmentation
* Built 3D sequential and 2D tabular degradation helpers in [`src/stress_test/degradations.py`](src/stress_test/degradations.py).
* Built [`experiments/run_stress_testing.py`](experiments/run_stress_testing.py) (`--mode real` for ZTF Parquet and `--mode gru` for sequential light curves across `20–80%` cadence dropout, `x1.5–x3.0` flux noise, and `photo_z` / `25–100%` missing redshift).
* Built [`experiments/run_noise_augmentation.py`](experiments/run_noise_augmentation.py) (`results/noise_augmentation_ablation.csv`), lifting `MCIF+Adaptive` AUROC by `+0.4675` on `SLSN` at `40%` dropout and `+0.1983` on `Kilonova` at `100%` missing redshift.
* Saved outputs in [`results/stress_test_degradation.csv`](results/stress_test_degradation.csv) and [docs/STRESS_TEST_RESULTS.md](docs/STRESS_TEST_RESULTS.md).

### Plotting Suite
* Added 300 DPI figure utilities in [`src/visualization/plots.py`](src/visualization/plots.py) and [`experiments/generate_figures.py`](experiments/generate_figures.py) (with `t-SNE` fallback when `umap-learn` is missing).
* Saved `roc_curves_comparison.png`, `model_win_distribution.png`, `adaptive_threshold_lift.png`, and `latent_umap_projection.png` in `figures/` ([docs/FIGURES_GUIDE.md](docs/FIGURES_GUIDE.md)).

### Real-Time Alert Stream
* Built [`src/streaming/alert_stream.py`](src/streaming/alert_stream.py) (`load_pretrained_astromcad_encoder`, `RealTimeAlertStream`, `compute_first_detection_day`) loading `HostClassifier.h5` (`124,942` params) in Keras 3.
* Ran daily trajectories from `-30` to `+70` days in [`experiments/run_realtime_stream.py`](experiments/run_realtime_stream.py) (`1,818` rows), saved [`results/realtime_trajectories.csv`](results/realtime_trajectories.csv) and [`figures/realtime_anomaly_trajectories.png`](figures/realtime_anomaly_trajectories.png) ([docs/REALTIME_STREAMING.md](docs/REALTIME_STREAMING.md)).

### Web Dashboard (`web/`)
* Built [`web/server.py`](web/server.py), [`web/live_engine.py`](web/live_engine.py), [`web/index.html`](web/index.html), [`web/styles.css`](web/styles.css), and [`web/app.js`](web/app.js) with light-curve playback, live server-side what-if stress testing, per-class similarity breakdown, algorithm comparisons, noise-augmentation ablation charts, 14-class benchmark filtering, and the figures viewer.
* Created empty [`docs/UI_SCREENSHOTS.md`](docs/UI_SCREENSHOTS.md) for storing UI screenshots.

---

## 3. Remaining Work

### Final Capstone Report
* Consolidate benchmark CSVs, figures, and takeaways into a written final report (`report/Deep_Astro_Final_Report.md`) for project submission.

---

## 4. Git Workflow Notes

```bash
git checkout main
git pull origin main
git checkout -b feature/my-change
# edit, test, commit
git push -u origin feature/my-change
```

* Keep large raw datasets out of Git (check `.gitignore`).
* Test experiment scripts standalone (`python experiments/...`) before merging.
* Keep `docs/` in sync when metrics or scripts change.
