# Deep_Astro System Architecture

This document traces how Deep_Astro takes raw multi-band telescope alerts and turns them into ranked follow-up candidates.

---

## 1. Why Closed-Set Classifiers Miss Rare Explosions

### The Airport Scanner Analogy
Think of an airport X-ray model trained on 12 common items (suitcases, laptops, shoes, bottles). If someone packs an unfamiliar object, a standard classifier still picks whichever of those 12 labels looks closest (say, "92% laptop").

Wide-field sky surveys run into the same problem:
* Surveys like ZTF and Rubin LSST trigger on millions of variable stars and explosions.
* Supervised classifiers force every new object into a known label such as Type Ia supernova.
* Rare transients like Kilonovae or Pair-Instability Supernovae get swallowed up under normal labels unless we check how far each event sits from *every* known class.

### Our Approach
We take the **second-to-last 100-unit layer of a trained recurrent classifier** as a feature vector, then score each object against **per-class anomaly detectors** and **per-cluster standardized thresholds**.

---

## 2. Pipeline Flowchart

```mermaid
flowchart TD
    subgraph Layer 1: Alert Ingestion & Preprocessing
        A1["Telescope Alert Stream (ZTF / Rubin LSST)"] --> B1["Milky Way Extinction Correction"]
        A2["Host Galaxy Spectroscopic / Photo Redshift"] --> B2["Cosmological Time-Dilation Normalization"]
        B1 --> B3["Multi-Passband Vector Packaging [f, ε, t, λ]"]
        B2 --> B3
    end

    subgraph Layer 2: Dual-Stream GRU Feature Extractor
        B3 --> C1["Sequential Stream (Masking NT=656)"]
        C1 --> C2["2x GRU Layers (100 units)"]
        C2 --> C3["Dense Temporal Feature Layer (100 units, tanh)"]
        A2 --> C4["Contextual Stream (Redshift & Extinction)"]
        C4 --> C5["Dense Context Layer (10 units, ReLU)"]
        C3 --> C6["Concatenation Layer (110D)"]
        C5 --> C6
        C6 --> C7["Dense Latent Projection Layer (100D, ReLU)"]
        C7 -.->|"Training Only"| C8["Softmax Classifier (12 Common Classes)"]
    end

    subgraph Layer 3: Latent Space Representation
        C7 ==>|"Extract Penultimate Layer"| D1["100D Latent Vector zs = E(Xs)"]
        D1 --> D2["Latent Vector Cache (< 8 MB RAM)"]
    end

    subgraph Layer 4: Multi-Model Anomaly Engines
        D2 --> E1["MCIF: 12 Class-Specific Isolation Forests"]
        D2 --> E2["MCLOF: 12 Class-Specific Local Outlier Factors"]
        D2 --> E3["Global Baseline: Single Isolation Forest"]
        D2 --> E4["Global Baseline: Global LOF"]
    end

    subgraph Layer 5: Decision & Scoring
        E1 --> F1["Cluster-Standardized Scoring: z = (score - μc) / σc"]
        E2 --> F1
        E3 --> F2["Static Global Threshold (τ)"]
        E4 --> F2
        F1 --> G1["Calibrated Anomaly Ranking Queue"]
        F2 --> G1
    end

    subgraph Layer 6: Follow-Up Priority Queue
        G1 --> H1["Top 2000 Follow-Up Candidate Queue"]
        H1 --> H2["Spectroscopic Follow-Up Telescopes"]
    end
```

---

## 3. How Each Layer Works

### 1. Preprocessing
* **No Interpolation**: Fitting splines or Gaussian processes across sparse light-curve gaps can invent fake peaks. Instead, each real observation goes straight in as a 4-number tuple:
  $$X_{sj} = [f_{sj}, \epsilon_{sj}, t_{sj}, \lambda_p]$$
  where $f_{sj}$ is flux scaled by 500, $\epsilon_{sj}$ is flux uncertainty, $t_{sj}$ is time relative to trigger scaled to $[0, 1]$, and $\lambda_p$ is the filter wavelength ($g=0.4827\,\mu\text{m}, r=0.6233\,\mu\text{m}$).
* **Rest-Frame Time Scaling**: Observation days are corrected for cosmological time dilation with $t = \frac{(T_{\text{obs}} - T_{\text{trigger}}) + 30}{100(1 + z)}$.
* **Zero-Padding & Masking**: Curves are padded up to $N_T = 656$ steps, and a Keras `Masking` layer skips padded zeros so missing future nights do not skew the score.

### 2. Dual-Stream GRU Encoder
* **Why GRU instead of LSTM?**: GRUs have fewer gates and weights than LSTMs, so they train faster and avoid overfitting on irregular transient sequences.
* **Two Input Streams**: Two stacked 100-unit GRU layers read the light curve (`100D` `tanh` output), while a small `10`-unit ReLU branch reads Galactic extinction $E(B-V)$ and host redshift $z$. Concatenating them gives a `110D` vector that feeds the penultimate `100D` ReLU layer.
* **Encoder Repurposing**: After training on 12 known classes, we drop the 12-way softmax head and keep the 100D layer as our feature extractor $E(X_s)$.

### 3. Latent Space Cache
* Compressing `656 × 4 = 2,624` floats into `100` numbers cuts memory size by **96.2%**.
* Storing 20,000 events takes roughly **8 MB** in `float32`, so all detector comparisons run quickly in laptop RAM.

### 4. Anomaly Detectors
1. **Multi-Class Isolation Forest (MCIF)**: Fits one Isolation Forest per known class ($I_1, \dots, I_C$) and takes $A(z_s) = \min_c (-I_c(z_s))$. An event only scores high if it looks abnormal to *every* known class.
2. **Multi-Class LOF (MCLOF)**: Fits one Local Outlier Factor model per known class to handle curved or non-spherical clusters.
3. **Global IF & Global LOF**: Single pooled baselines trained across all known classes together.

### 5. Per-Cluster Adaptive Thresholding
* **Why One Cutoff Fails**: Bright Kilonovae reach around $+0.08$ in raw MCIF, while subtle Calcium-Rich Transients (CaRTs) sit near $-0.05$—right next to normal core-collapse supernovae around $-0.07$. Any single cutoff low enough to catch CaRTs triggers too many false alarms.
* **Standardized z-Score**:
  $$z_{\text{calibrated}} = \frac{-I_{c^*}(z_s) - \mu_{c^*}}{\sigma_{c^*}} \quad \text{where } c^* = \arg\min_c (-I_c(z_s))$$
  Every class cluster gets centered on its own validation mean $\mu_{c^*}$ and spread $\sigma_{c^*}$.

---

## 4. Alert Lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant T as Survey Telescope
    participant P as Preprocessing & Masking
    participant E as Deep GRU Encoder
    participant A as MCIF / MCLOF Engines
    participant D as Adaptive Thresholding
    participant Q as Follow-Up Queue

    T->>P: Raw alert [flux, error, MJD, filter] + host [z, E(B-V)]
    P->>P: Scale flux, normalize rest-frame time, pad to NT=656
    P->>E: Pass [lc_input, context_input]
    E->>E: Run GRU + context branches and concatenate
    E->>A: Output 100D latent vector zs
    A->>A: Score against each known class detector
    A->>D: Pass per-class score row [-I1(zs), ..., -IK(zs)]
    D->>D: Pick nearest class and standardize z = (score - μc) / σc
    alt z > Threshold (or Top 2000 Candidate)
        D->>Q: Flag as rare anomaly candidate
        Q->>T: Queue spectroscopic follow-up
    else Normal Event
        D->>Q: Keep as known transient
    end
```

---

## 5. Code Map

| Component | File | Main Symbols |
| :--- | :--- | :--- |
| **Data Cleaning** | [`src/data_cleaning.py`](file:///c:/Users/91948/Desktop/Deep_Astro/src/data_cleaning.py) | `clean_benchmark_dataset` |
| **GRU Encoder** | [`src/models/encoder.py`](file:///c:/Users/91948/Desktop/Deep_Astro/src/models/encoder.py) | `build_transient_encoder`, `extract_latent_space` |
| **Anomaly Detectors** | [`src/anomaly/detectors.py`](file:///c:/Users/91948/Desktop/Deep_Astro/src/anomaly/detectors.py) | `MultiClassIsolationForest`, `MultiClassLOF`, `GlobalIsolationForest`, `GlobalLOF` |
| **Adaptive Thresholding** | [`src/thresholding/adaptive.py`](file:///c:/Users/91948/Desktop/Deep_Astro/src/thresholding/adaptive.py) | `ClusterStandardizedScorer`, `EmpiricalQuantileNormalizer` |
| **Degradations / Stress Tests** | [`src/stress_test/degradations.py`](file:///c:/Users/91948/Desktop/Deep_Astro/src/stress_test/degradations.py) | `simulate_cadence_dropouts`, `simulate_photometric_noise`, `simulate_redshift_degradation` |
| **Real-Time Alert Stream** | [`src/streaming/alert_stream.py`](file:///c:/Users/91948/Desktop/Deep_Astro/src/streaming/alert_stream.py) | `load_pretrained_astromcad_encoder`, `RealTimeAlertStream`, `compute_first_detection_day` |
| **Metrics** | [`src/evaluation/metrics.py`](file:///c:/Users/91948/Desktop/Deep_Astro/src/evaluation/metrics.py) | `compute_auroc`, `compute_aucpr`, `compute_recall_at_budget` |
| **Benchmark Runner** | [`experiments/run_benchmark.py`](file:///c:/Users/91948/Desktop/Deep_Astro/experiments/run_benchmark.py) | `run_benchmark` |
