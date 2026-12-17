# Deep_Astro: Project Implementation Stages & Work Breakdown Structure

> **Purpose**: This document outlines the roadmap, completed milestones, and decoupled future work stages for the Deep_Astro project. It serves as an integration guide so that multiple team members and collaborators can work independently on separate Git branches and seamlessly merge their contributions into the `main` branch.

---

## 1. Project Implementation Roadmap Overview

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                DEEP_ASTRO STAGE ROADMAP                                │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ COMPLETED & INTEGRATED ON MAIN                                                         │
│   ├── Stage 1: Architecture, Theory & Documentation Foundation [DONE]                  │
│   ├── Stage 2: Toolchain & Dependency Verification [DONE]                              │
│   ├── Stage 3: Data Ingestion, Cleaning & Preprocessing Pipeline [DONE]                │
│   ├── Stage 4: Multi-Model Anomaly Detection & 14-Class Real Benchmark [DONE]          │
│   ├── Stage 4.5: End-to-End Dual-Stream GRU + MCIF + Adaptive Demo [DONE]              │
│   ├── Stage 5: Observational Robustness & Stress-Testing Suite [DONE - PR #1 Merged]   │
│   └── Stage 6: Scientific Visualization & Plotting Suite [DONE - Merged]               │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ REMAINING WORK (Modular Branches)                                                      │
│   ├── Stage 7: Real-Time Alert Stream & GRU Sequential Pipeline (Branch: feature/stage-7)│
│   └── Stage 8: Capstone Report, Presentation Deck & Integration (Branch: feature/stage-8)│
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Completed Stages (Integrated on `main`)

The following stages have been implemented, tested, and integrated into `main`:

### Stage 1: System Architecture, Theory & Documentation Foundation
* **Status**: **Completed**
* **Key Deliverables**:
  * [docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md): Complete 6-layer architecture flowchart, plain-English airport scanner analogy, and alert lifecycle sequence diagram.
  * [docs/DATA_STRATEGY.md](docs/DATA_STRATEGY.md): Theoretical proof of subsampling efficacy in Isolation Forests (avoiding swamping/masking) and memory-safe compute boundaries (< 250 MB RAM).
  * [docs/DATASET_SPLIT_GUIDE.md](docs/DATASET_SPLIT_GUIDE.md): The "identical test set" principle for fair algorithm benchmarking.
  * [docs/EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md): Detailed experimental protocols for the 3 project objectives.

### Stage 2: Toolchain & Dependency Setup
* **Status**: **Completed**
* **Key Deliverables**:
  * Configured and validated production environment: Python 3.12, TensorFlow 2.21, Keras 3.15, Scikit-learn 1.8, Astropy 8.0, PyERFA, Astromcad 1.2.7, Pandas 3.0, NumPy 2.4, SciPy 1.17, Gdown.
  * Version-pinned [`requirements.txt`](requirements.txt) and root [`.gitignore`](.gitignore).

### Stage 3: Data Ingestion, Cleaning & Leakage-Free Preprocessing
* **Status**: **Completed**
* **Key Deliverables**:
  * Downloaded official ZTF ALeRCE benchmark dataset (`93,171` training / `23,180` test transients).
  * Implemented automated pipeline in [`src/data_cleaning.py`](src/data_cleaning.py).
  * Removed unclassified `Periodic-Other` contamination (`92,311` train / `22,978` test clean objects).
  * Extracted 186 numerical features; fitted median imputation strictly on training data.
  * Applied `RobustScaler` with $[5.0, 95.0]$ percentile range to normalize extreme astronomical variations.
  * Exported clean master Parquet files (`clean_train.parquet`, `clean_test.parquet`) and laptop-friendly split (`stratified_train_5k.npz`, 4,363 samples, 2.6 MB).
  * Exported metadata summary in `data/processed/dataset_summary.json`.

### Stage 4: Multi-Model Anomaly Detection & 14-Class Real Benchmark
* **Status**: **Completed**
* **Key Deliverables**:
  * Implemented 4 core anomaly algorithms in [`src/anomaly/detectors.py`](src/anomaly/detectors.py): Global IF, MCIF, Global LOF, and Multi-Class LOF (MCLOF).
  * Implemented dynamic class-dependent thresholding in [`src/thresholding/adaptive.py`](src/thresholding/adaptive.py): Cluster-Standardized Scoring and Quantile Normalization (Objective 1).
  * Implemented and executed automated benchmark across all 14 classes in [`experiments/real_data_benchmark.py`](experiments/real_data_benchmark.py).
  * Recorded master results in [`results/benchmark_all_14_classes.csv`](results/benchmark_all_14_classes.csv).
  * Documented full empirical findings in [docs/BENCHMARK_RESULTS.md](docs/BENCHMARK_RESULTS.md) (MCIF won 6 classes, Global IF won 4 classes, Global LOF won 2 classes, MCIF+Adaptive won 2 classes).

### Stage 4.5: End-to-End Dual-Stream GRU + MCIF + Adaptive Demo
* **Status**: **Completed**
* **Key Deliverables**:
  * Implemented [`experiments/demo_gru.py`](experiments/demo_gru.py) connecting [`src/models/encoder.py`](src/models/encoder.py) (padded `(N, 656, 4)` multi-passband light curves + `[extinction, redshift]` context), `MultiClassIsolationForest`, and `ClusterStandardizedScorer`.

### Stage 5: Observational Robustness & Stress-Testing Suite (Objective 3)
* **Status**: **Completed** (PR #1 merged & verified on `main`)
* **Key Deliverables**:
  * Unified 3D sequential light-curve/context degradations and 2D tabular sweep helpers in [`src/stress_test/degradations.py`](src/stress_test/degradations.py).
  * Implemented dual-mode experiment runner [`experiments/run_stress_testing.py`](experiments/run_stress_testing.py) (`--mode real` for ZTF Parquet and `--mode gru` for Dual-Stream GRU light-curve + context sweeps across cadence dropout `20–80%`, photometric noise `x1.5–x3.0`, and `photo_z` / `25–100%` missing redshift).
  * Recorded verified outputs in [`results/stress_test_degradation.csv`](results/stress_test_degradation.csv) and [docs/STRESS_TEST_RESULTS.md](docs/STRESS_TEST_RESULTS.md).

### Stage 6: Scientific Visualization & Plotting Suite
* **Status**: **Completed** (`feature/stage-6-visualizations` merged & verified on `main`)
* **Key Deliverables**:
  * Implemented modular 300 DPI plotting utilities in [`src/visualization/plots.py`](src/visualization/plots.py) and automated runner [`experiments/generate_figures.py`](experiments/generate_figures.py).
  * Added `umap-learn>=0.5.0` to [`requirements.txt`](requirements.txt) (with automatic `t-SNE` fallback when `umap-learn` is not installed).
  * Generated all 4 publication figures in `figures/`: `roc_curves_comparison.png`, `model_win_distribution.png`, `adaptive_threshold_lift.png`, and `latent_umap_projection.png`.
  * Documented visual interpretations and reproduction instructions in [docs/FIGURES_GUIDE.md](docs/FIGURES_GUIDE.md).

---

## 3. Work Breakdown Structure for Remaining Stages (Collaborator Guide)

To allow contributors to work concurrently without merge conflicts or breaking the working `main` branch, the remaining tasks are split into two decoupled stages:

```
                                           main (Stages 1–6)
                                                   │
                                  ┌────────────────┴────────────────┐
                                  ▼                                 ▼
                             [ Stage 7 ]                       [ Stage 8 ]
                            Alert Stream                      Final Report
                         feature/stage-7                   feature/stage-8
                                  │                                 │
                                  └────────────────┬────────────────┘
                                                   ▼
                                            Merged into main
```

### ⚡ Stage 7: Real-Time Alert Stream Simulator & Sequential GRU Pipeline

* **Objective**: Connect the trained recurrent neural network (GRU) encoder to simulate streaming alerts in real-time and compute early anomaly scores (from $-30$ to $+70$ days relative to trigger).
* **Suggested Assignee**: Collaborator / Team Member C
* **Git Branch**: `feature/stage-7-alert-streaming`
* **Input Files Required**:
  * `src/models/encoder.py`
  * `astromcad` pre-trained weights (`HostClassifier.h5`, `NoHostClassifier.h5`)
* **Deliverables**:
  1. Create alert streaming simulator: `src/streaming/alert_stream.py`.
  2. Create experiment script: `experiments/run_realtime_stream.py`.
  3. Implement temporal anomaly trajectory tracking:
     * Compute $A(z_s, t)$ at 1-day intervals from trigger $-30$ to $+70$ days.
     * Demonstrate early detection of fast transients (Kilonovae / SLSN) *before* or *at* peak brightness.
  4. Output trajectory CSV: `results/realtime_trajectories.csv`.
  5. Write documentation: `docs/REALTIME_STREAMING.md`.
* **Acceptance Criteria**:
  * Successfully loads GRU weights and computes anomaly scores at varying light-curve phases.
  * Proves whether anomalies can be detected within 3–5 days post-trigger.

---

### 📝 Stage 8: Capstone Report, Presentation Deck & Integration

* **Objective**: Consolidate all empirical findings into a final project report (PDF / LaTeX / Markdown) and presentation slide deck.
* **Suggested Assignee**: All Team Members / Lead Integrator
* **Git Branch**: `feature/stage-8-final-report`
* **Input Files Required**:
  * All benchmark CSVs in `results/`
  * All figures in `figures/`
  * Documentation in `docs/`
* **Deliverables**:
  1. Final project report draft: `report/Deep_Astro_Final_Report.md` (or LaTeX).
  2. Presentation outline & slide deck content: `report/presentation_slides.md`.
  3. Executive summary for college capstone evaluators.
  4. Final repository cleanup and release tag `v1.0-final`.
* **Acceptance Criteria**:
  * Report includes introduction, mathematical formulation, base paper comparison, empirical results, and discussion of research gaps.
  * Slides ready for project defense / viva.

---

## 4. Git Collaboration & Integration Workflow

To ensure no collaborator accidentally breaks working code on `main`, adhere to this pull-request workflow:

```bash
# Step 1: Start from the latest clean main branch
git checkout main
git pull origin main

# Step 2: Create your designated stage branch
git checkout -b feature/stage-5-stress-testing

# Step 3: Work, commit, and push to your feature branch
git add .
git commit -m "feat(stage-5): implement cadence dropout simulator and benchmark"
git push -u origin feature/stage-5-stress-testing

# Step 4: Merge back into main when your stage is complete
git checkout main
git pull origin main
git merge feature/stage-5-stress-testing --no-ff -m "merge: integrate Stage 5 stress-testing suite"
git push origin main
```

### Integration Rules:
1. **Never commit large data files directly to Git**: Verify that new data outputs are covered by `.gitignore`.
2. **Every script must run standalone**: Test your script (`python experiments/...`) before opening a pull request.
3. **Update docs alongside code**: Whenever code is added or updated, add the corresponding explanation to `docs/`.
