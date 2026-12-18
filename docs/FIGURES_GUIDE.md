# Guide to the 300 DPI Figures

Quick notes on what each generated figure in `figures/` shows and how to re-run `experiments/generate_figures.py`.

---

## 1. Figures Overview

| File | What It Shows | Main Takeaway |
| :--- | :--- | :--- |
| [`figures/roc_curves_comparison.png`](../figures/roc_curves_comparison.png) | ROC curves across `SLSN`, `SNII`, `SNIa`, `SNIbc` | Compares tree-based detectors against LOF on tight vs. diffuse classes. |
| [`figures/model_win_distribution.png`](../figures/model_win_distribution.png) | 14-class real ZTF AUROC & win counts | MCIF leads overall (`0.6506` mean AUROC, 6 class wins); Global IF wins 4, Global LOF 2, MCIF+Adaptive 2. |
| [`figures/adaptive_threshold_lift.png`](../figures/adaptive_threshold_lift.png) | Raw vs. standardized scores on CaRTs | Cluster standardization pushes CaRTs into the positive tail away from normal supernovae. |
| [`figures/latent_umap_projection.png`](../figures/latent_umap_projection.png) | 2D projection of 100D GRU embeddings | Shows tight known-class clusters alongside out-of-distribution anomalies. |

---

## 2. Notes on Each Plot

### Figure 1: ROC Curves (`figures/roc_curves_comparison.png`)
A 2x2 grid covering `(a) SLSN`, `(b) SNII`, `(c) SNIa`, and `(d) SNIbc`:
* **SLSN**: Very bright, slow-evolving supernovae that scatter broadly in feature space. Local density (`Global LOF`) handles that diffuse spread better than axis-aligned tree splits.
* **SNII**: Hydrogen-rich core-collapse supernovae with ~100-day plateaus that form a clear group, where `Global IF` and `MCIF` separate them well.
* **SNIa**: White dwarf explosions whose subtypes (`normal`, `91bg-like`, `Iax`) make one-vs-rest separation noisy for any global model.
* **SNIbc**: Stripped-envelope supernovae sitting between `SNIa` and `SNII`, where per-class `MCIF` edges ahead.

### Figure 2: 14-Class Benchmark & Win Counts (`figures/model_win_distribution.png`)
Built directly from `results/benchmark_all_14_classes.csv`:
* **Mean AUROC**: `MCIF` (`0.6506`) > `MCIF + Adaptive` (`0.6423`) > `Global IF` (`0.6252`) > `Global LOF` (`0.6082`) > `MCLOF` (`0.5529`).
* **Wins**: `MCIF` wins 6 classes (`SNIa`, `SNIbc`, `CEP`, `DSCT`, `E`, `RRL`), `Global IF` wins 4 (`SNII`, `CV/Nova`, `QSO`, `YSO`), `Global LOF` wins 2 (`SLSN`, `AGN`), and `MCIF + Adaptive` wins 2 (`Blazar`, `LPV`).

### Figure 3: Adaptive Threshold Score Separation (`figures/adaptive_threshold_lift.png`)
Compares `12,040` normal events against `14` Calcium-Rich Transients (`CaRT`):
* **Before (Panel a)**: CaRTs fade fast and look close to `SNIb/c`, so their raw MCIF score (`~ -0.04`) overlaps heavily with normal supernovae (`~ -0.06`). Any single cutoff $\tau$ that catches CaRTs drags thousands of normal supernovae across the line.
* **After (Panel b)**: Centering and dividing by the nearest cluster's $\mu_c$ and $\sigma_c$ puts normal events near $z \approx 0$ and shifts CaRTs into the positive tail ($z > 3.0$).

### Figure 4: 2D Latent Space Projection (`figures/latent_umap_projection.png`)
Projects the 100D GRU vectors into 2D (`UMAP`, or `t-SNE` fallback):
* `SNIa` forms a compact group, core-collapse classes (`SNII`, `SNIb`, `SNIc`) branch nearby, and `AGN` / `SLSN-I` / `TDE` sit in broader regions.
* Rare anomalies (`CaRT`, `Kilonova`, `PISN`, `ILOT`, `uLens-BSR`) fall outside or on the edges of those known clusters—with `CaRT` sitting right beside `SNIb`, matching why it is the hardest subtle outlier to catch.

---

## 3. Regenerating the Plots

```bash
python3 -m pip install -r requirements.txt
python experiments/generate_figures.py
```

The plotting helpers in `src/visualization/plots.py` (`plot_roc_curves_comparison`, `plot_model_win_distribution`, `plot_adaptive_threshold_lift`, `plot_latent_umap_projection`) can also be imported directly in notebooks or scripts.
