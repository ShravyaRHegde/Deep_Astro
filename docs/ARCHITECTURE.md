# Model & Scoring Formulas

## 1. Two-Part Pipeline

Deep_Astro splits transient anomaly detection into two steps:

1. **Sequential Encoder**: Maps irregularly sampled, multi-band optical light curves into a 100-dimensional vector space where known transient classes cluster together.
2. **Per-Class Anomaly Detection & Adaptive Scoring**: Fits a separate boundary around each known class so rare events stand out without falsely flagging distinct known classes like SLSN-I or AGN.

---

## 2. GRU Encoder Details

### Inputs
Each observation $j$ of transient $s$ is represented as a 4-value tuple without interpolation:
$$X_{sj} = [f_{sj}, \epsilon_{sj}, t_{sj}, \lambda_p]$$
- $f_{sj}$: Flux scaled by $500$
- $\epsilon_{sj}$: Measurement uncertainty scaled by $500$
- $t_{sj}$: Normalized observer time relative to trigger
- $\lambda_p$: Filter wavelength ($g=0.4827\,\mu\text{m}, r=0.6233\,\mu\text{m}$)

### Layers
- **Masking**: Ignores zero-padded steps up to $N_T = 656$.
- **Recurrent Branch**: 2 stacked GRU layers with 100 hidden units each, followed by a 100-unit `tanh` dense layer.
- **Context Branch**: Takes host galaxy redshift and Galactic extinction through a 10-unit ReLU dense layer.
- **Fusion & Latent Layer**: Concatenates both branches (`110D`) into a 100-unit ReLU dense layer ($z_s = E(X_s)$).
- **Training Head**: 12-unit softmax classifier trained with class-weighted categorical cross-entropy, removed after training.

---

## 3. Anomaly Detectors

### Multi-Class Isolation Forest (MCIF)
Fits one Isolation Forest $I_c$ per known class $c \in \{1, \dots, C\}$ on the 100D embeddings and keeps the smallest anomaly score:
$$A_{\text{MCIF}}(z_s) = \min_{c=1 \dots C} \left( -I_c(z_s) \right)$$
If $z_s$ fits any known class well, $-I_c(z_s)$ is small for that class so the minimum stays low. If it looks odd to every class, $A_{\text{MCIF}}(z_s)$ is high.

### Multi-Class Local Outlier Factor (MCLOF)
Computes class-conditional local reachability density against each class cluster separately:
$$A_{\text{MCLOF}}(z_s) = \min_{c=1 \dots C} \text{LOF}_c(z_s)$$

---

## 4. Adaptive Thresholding

A single fixed threshold $\tau$ tends to miss faint or subtle outliers like Calcium-Rich Transients (CaRTs) because they sit near standard core-collapse supernovae in raw score space.

1. **Cluster-Standardized Scoring**:
   Centers and scales each raw score using the validation mean ($\mu_{c^*}$) and standard deviation ($\sigma_{c^*}$) of the nearest class $c^*$:
   $$A_{\text{std}}(z_s) = \frac{-I_{c^*}(z_s) - \mu_{c^*}}{\sigma_{c^*}} \quad \text{where } c^* = \arg\min_c (-I_c(z_s))$$
2. **Empirical Quantile Normalization**:
   Converts raw scores into empirical CDF percentiles $[0, 1]$ per cluster so tight and diffuse classes share the same cutoff scale.
