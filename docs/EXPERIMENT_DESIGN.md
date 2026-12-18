# Experiment Plan & Evaluation Metrics

## 1. Questions We Test

1. **Adaptive Thresholding**: Does standardizing anomaly scores per class cluster catch faint/subtle anomalies like CaRTs without flooding normal supernovae with false alerts?
2. **Detector Choice**: On identical train/val/test splits, where does MCIF beat Global IF, Global LOF, and Multi-Class LOF (MCLOF), and where do density methods win?
3. **Noisy & Incomplete Observations**: How fast does AUROC fall when nights drop out, flux noise rises, or host redshift goes missing—and can training the GRU with simulated noise recover it?

---

## 2. Survey-Realistic Imbalance Setup

Real sky surveys see hundreds of ordinary transients for every genuinely rare explosion:
- **Common classes**: 12,040 events (`SNIa`, `SNII`, `SLSN-I`, `AGN`, etc.)
- **Rare anomalies**: 54 events (`Kilonova`, `PISN`, `ILOT`, `CaRT`, `uLens-BSR`)
- **Imbalance ratio**: ~223:1
- **Repeated folds**: Metrics are checked across stratified splits to verify stability.

### Metrics Tracked
- **AUROC**: Separability across all score thresholds.
- **AUCPR**: Precision-recall area under heavy class imbalance.
- **Recall @ Top-2000**: Fraction of real anomalies recovered if astronomers only have telescope time to follow up the top 2,000 alerts.
- **Per-Class Recall**: Separate breakdown for subtle classes like CaRTs.

---

## 3. Stress Tests (`src/stress_test/degradations.py`)

1. **Cadence Dropout**: Randomly removes `20%`, `40%`, `60%`, and `80%` of observation nights to mimic clouds, lunar gaps, or telescope downtime.
2. **Photometric Noise**: Adds scaled Gaussian error to fluxes:
   $$f_{\text{perturbed}} = f + \mathcal{N}(0, \alpha \cdot \epsilon) \quad \text{for } \alpha \in \{1.0, 1.5, 2.0, 3.0\}$$
3. **Redshift Degradation**:
   - Exact spectroscopic host redshift ($z_{\text{spec}}$)
   - Noisy photometric redshift ($\sigma_z = 0.05(1+z)$)
   - Missing redshift ($25\%$–$100\%$ zeroed out)
