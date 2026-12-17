# Stage 7: Real-Time Alert Stream & Sequential GRU Pipeline

## 1. Overview

This document details **Stage 7** of Deep_Astro: connecting the Dual-Stream GRU encoder (initialized with `astromcad`'s pre-trained `HostClassifier.h5` weights) to an incremental alert stream simulator that tracks anomaly scores $A(z_s, t)$ at **1-day intervals from $-30$ to $+70$ days** relative to alert trigger.

---

## 2. Implementation Architecture

* **Streaming Engine** ([`src/streaming/alert_stream.py`](../src/streaming/alert_stream.py)):
  * `load_pretrained_astromcad_encoder`: Builds the 12-class, 100D latent Dual-Stream GRU (`124,942` parameters) and loads `astromcad`'s pre-trained `HostClassifier.h5` weights directly in Keras 3 (bypassing legacy `time_major=False` HDF5 config deserialization).
  * `normalize_light_curve_time`: Applies cosmological time-dilation scaling $t = \frac{\Delta T_{\text{obs}} + 30}{100(1 + z)}$.
  * `truncate_light_curve_at_day`: Zeroes all observations with $t_{\text{obs}} > t_{\text{current}}$ so the GRU `Masking(mask_value=0.0)` layer sees only alerts received up to day $t$.
  * `RealTimeAlertStream.stream_trajectories`: Deduplicates unchanged observation prefixes across consecutive days and evaluates all unique prefixes in one batched forward pass, then scores them with `MultiClassIsolationForest` and `ClusterStandardizedScorer`.
* **Experiment Runner** ([`experiments/run_realtime_stream.py`](../experiments/run_realtime_stream.py)):
  * Loads `HostClassifier.h5` (`124,942` params), performs 6 epochs of phase-augmented adaptation on 5 common baseline classes (`AGN`, `SLSN-I`, `SNII`, `SNIa`, `SNIb`), calibrates the 95th-percentile threshold (`Raw MCIF: +0.0250`, `Adaptive z: +1.7772`), and streams 18 evaluation transients (`SNIa`, `SNII`, `SNIb`, `Kilonova`, `CaRT`, `PISN`, `uLens-BSR`) across 101 daily epochs (`1,818` total trajectory rows).

---

## 3. Verified Early-Detection Results (Post-Trigger Window: Day `0` to `+70`)

Calibrated 95th-percentile threshold: **`Adaptive z > +1.78`** (`+1.7772`).

| Event ID | Category | Peak Day | First Flagged Day (Post-0) | Lead Time vs. Peak | Max Post-0 `z` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `SNIa_1` | Normal | 16.2d | Day +0 | +16.2d | +3.09 |
| `SNIa_2` | Normal | 17.5d | Day +0 | +17.5d | +3.02 |
| `SNII_1` | Normal | 11.0d | Never | — | +1.74 |
| `SNII_2` | Normal | 11.1d | Never | — | +1.48 |
| `SNIb_1` | Normal | 11.1d | Day +0 | +11.1d | +1.86 |
| `SNIb_2` | Normal | 15.0d | Never | — | +1.56 |
| `Kilonova_1` | **ANOMALY** | 3.4d | **Day +6** | -2.6d | +1.93 |
| `Kilonova_2` | **ANOMALY** | 2.7d | **Day +0** | **+2.7d** | +2.60 |
| `Kilonova_3` | **ANOMALY** | 3.9d | **Day +3** | **+0.9d** | +2.75 |
| `CaRT_1` | **ANOMALY** | 6.5d | **Day +0** | **+6.5d** | +2.51 |
| `CaRT_2` | **ANOMALY** | 5.5d | Never | — | +1.62 |
| `CaRT_3` | **ANOMALY** | 6.2d | **Day +0** | **+6.2d** | +3.10 |
| `PISN_1` | **ANOMALY** | 32.0d | **Day +2** | **+30.0d** | +2.10 |
| `PISN_2` | **ANOMALY** | 27.3d | Never | — | +1.70 |
| `PISN_3` | **ANOMALY** | 31.6d | **Day +0** | **+31.6d** | +3.43 |
| `uLens-BSR_1` | **ANOMALY** | 19.5d | **Day +2** | **+17.5d** | +2.57 |
| `uLens-BSR_2` | **ANOMALY** | 16.2d | Day +28 | -11.8d | +2.45 |
| `uLens-BSR_3` | **ANOMALY** | 16.9d | Never | — | +1.64 |

### Key Observations
1. **Early Post-Trigger Detection (0–3 Days)**: `Kilonova_2/3` (`Day +0`, `Day +3`), `CaRT_1/3` (`Day +0`), `PISN_1/3` (`Day +2`, `Day +0`), and `uLens-BSR_1` (`Day +2`) are all flagged within **0–3 days post-trigger**, providing **+0.9d to +31.6d** of lead time before peak brightness.
2. **Double-Burst Detection (`uLens-BSR`)**: As seen in [`figures/realtime_anomaly_trajectories.png`](../figures/realtime_anomaly_trajectories.png), `uLens-BSR` re-crosses the threshold after its second lensing burst (~Day `+35` to `+55`).
3. **Pre-Peak Normal Baseline Behavior**: `SNII` (`100%`) and `SNIb_2` stay below threshold post-trigger, while `SNIa` exhibits elevated early scores (`Day 0..+15`) before settling below `z = +1.0` after peak—highlighting why denser early-phase training snapshots (`0..15` days) are beneficial for suppressing early `SNIa` false alarms.

---

## 4. Outputs & Reproduction

* **CSV Trajectory Log**: [`results/realtime_trajectories.csv`](../results/realtime_trajectories.csv) (`1,818` rows)
* **Trajectory Visualization**: [`figures/realtime_anomaly_trajectories.png`](../figures/realtime_anomaly_trajectories.png)

```bash
python experiments/run_realtime_stream.py
```
