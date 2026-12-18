# Train, Validation & Test Split Rules

## 1. Why the Split Order Matters

When comparing anomaly detectors (Global IF, MCIF, Global LOF, MCLOF, MCIF + Adaptive), every detector needs to see the exact same data splits. Otherwise, differences in AUROC could just come from lucky sampling rather than the algorithm itself.

---

## 2. Standard Split Layout

1. **Training Split (Known Classes Only, ~3,000–5,000 samples)**:
   - Stratified across the known baseline classes (~250–400 per class).
   - Used to fit Global IF, MCIF, Global LOF, and MCLOF.
2. **Validation Split (Known Classes Only, ~1,000 samples)**:
   - Used exclusively to measure each cluster's baseline mean $\mu_c$, standard deviation $\sigma_c$, and quantile thresholds (`ClusterStandardizedScorer` / `EmpiricalQuantileNormalizer`).
3. **Test Split (Known Classes + Unseen Rare Anomalies)**:
   - Survey-realistic benchmark uses **12,040 common transients + 54 rare anomalies** (~223:1 ratio).
   - Every detector scores this exact same held-out test set so AUROC, AUCPR, and Recall@2000 comparisons are apples-to-apples.

---

## 3. Why Subsampling Keeps Both Accuracy and Speed High

* **Isolation Forest Swamping**: Fitting trees on 100,000 points packs normal events around anomalies and makes outliers harder to isolate. Subsamples of `256`–`1,000` points isolate outliers in just a few splits (Liu et al., 2008).
* **LOF Scaling**: Local Outlier Factor computes $k$-nearest neighbor distances ($O(N^2)$ worst-case or $O(N \log N)$ with trees). On 3,000–5,000 training vectors, LOF finishes in seconds on a laptop; on 100,000 raw curves, it would stall.

---

## 4. Two-Step Embedding Cache Flow

1. **Encode Once**: Pass raw light curves through the GRU in mini-batches of 128 and cache the 100D vectors.
2. **Benchmark Fast**: Run Global IF, MCIF, Global LOF, MCLOF, and adaptive scoring directly on the cached 100D arrays in seconds.
