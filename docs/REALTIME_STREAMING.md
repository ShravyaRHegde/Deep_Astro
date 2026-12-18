# Real-Time Alert Stream & Pre-Trained GRU Results

Notes on connecting `astromcad`'s pre-trained `HostClassifier.h5` GRU weights to our day-by-day alert stream simulator from `-30` to `+70` days around trigger.

---

## 1. How It Works

* **Streaming Engine** ([`src/streaming/alert_stream.py`](../src/streaming/alert_stream.py)):
  * `load_pretrained_astromcad_encoder`: Builds the 12-class, 100D latent Dual-Stream GRU (`124,942` parameters) and loads `HostClassifier.h5` weights directly in Keras 3 (working around legacy `time_major=False` config errors).
  * `normalize_light_curve_time`: Scales days into rest-frame units via $t = \frac{\Delta T_{\text{obs}} + 30}{100(1 + z)}$.
  * `truncate_light_curve_at_day`: Zeroes out observations after `day` so the `Masking(mask_value=0.0)` layer sees only data received so far.
  * `RealTimeAlertStream.stream_trajectories`: Skips duplicate day prefixes to batch inference, then scores embeddings through `MultiClassIsolationForest` and `ClusterStandardizedScorer`.
* **Runner** ([`experiments/run_realtime_stream.py`](../experiments/run_realtime_stream.py)):
  * Fine-tunes for 6 epochs across random phase prefixes on 5 baseline classes (`AGN`, `SLSN-I`, `SNII`, `SNIa`, `SNIb`), sets the 95th-percentile threshold (`Raw MCIF: +0.0250`, `Adaptive z: +1.7772`), and tracks 18 test events over 101 days (`1,818` rows).

---

## 2. Post-Trigger Early Detection (`Day 0` to `+70`)

Threshold: **`Adaptive z > +1.78`** (`+1.7772`).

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

### Key Patterns
1. **Flags within 0–3 days**: `Kilonova_2/3` (`Day +0`, `Day +3`), `CaRT_1/3` (`Day +0`), `PISN_1/3` (`Day +2`, `Day +0`), and `uLens-BSR_1` (`Day +2`) get flagged right after trigger, giving `+0.9d` to `+31.6d` of notice before peak light.
2. **Binary microlensing second bump (`uLens-BSR`)**: In [`figures/realtime_anomaly_trajectories.png`](../figures/realtime_anomaly_trajectories.png), `uLens-BSR` climbs back above the cutoff around `Day +35` to `+55` when the second peak arrives.
3. **Early `SNIa` spikes**: `SNII` and `SNIb_2` stay quiet after Day `0`, whereas `SNIa` briefly crosses the cutoff during `Day 0..+15` before settling below `z = +1.0` after peak. Including more early-phase (`0..15d`) prefixes in calibration would reduce those early `SNIa` false flags.

---

## 3. Outputs & Command

* CSV log: [`results/realtime_trajectories.csv`](../results/realtime_trajectories.csv) (`1,818` rows)
* Plot: [`figures/realtime_anomaly_trajectories.png`](../figures/realtime_anomaly_trajectories.png)

```bash
python experiments/run_realtime_stream.py
```
