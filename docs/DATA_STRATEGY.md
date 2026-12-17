# Data Strategy & Compute Notes

## 1. Why We Keep Memory Usage Low

Sky survey datasets often contain tens of thousands of multi-band light curves, which can quickly eat up RAM on a regular laptop if you load every raw sequence at once. This note explains how Deep_Astro keeps runs lightweight without losing accuracy.

---

## 2. Does Subsampling Hurt Anomaly Detection?

### Why Smaller Subsamples Actually Help
For tree-based and density-based outlier models (Isolation Forest and LOF), throwing the full raw catalog at the detector does not automatically improve boundaries and can make detection worse:

1. **Swamping and Masking in Isolation Forests**:
   - *Swamping* happens when normal points crowd around an outlier, forcing trees to take more splits to isolate it and making it look normal.
   - *Masking* happens when several outliers sit close together and get grouped into the same branch.
   - Liu et al. (2008) showed that Isolation Forests work best with **subsamples of 256 to 512 points per tree**.

2. **Latent Representation Compression**:
   - Raw light curves consist of sequential matrices ($N_{\text{timesteps}} \times 4$ dimensions).
   - Once mapped by the recurrent neural network encoder, each event is represented by a compact **100-dimensional vector**.
   - A dataset of 20,000 objects in a 100-dimensional float32 representation requires only:
     $$20{,}000 \times 100 \times 4\text{ bytes} \approx 8\text{ MB of RAM}$$
   - Therefore, the anomaly detection stage operates on lightweight vectors rather than heavy time-series arrays.

3. **Stratified Representative Sampling**:
   - Rather than loading arbitrary data chunks, we use stratified sampling that mirrors the true astronomical event distribution:
     - Common transients: ~12,040 objects
     - Rare anomalous events: ~54 objects (~220:1 ratio)
   - Running evaluation across repeated independent folds (e.g., 50-fold cross-validation) provides high statistical confidence without requiring massive memory allocations.

---

## 3. Recommended Workflow on Personal Hardware

1. **Feature Extraction in Batches**:
   When encoding raw light curves through the deep neural network, pass data in batches of 128 to 256 using Python generators. This keeps memory usage below 500 MB.
2. **Latent Vector Caching**:
   Save extracted 100-dimensional vectors to compact compressed files (`.npz` or `.parquet`). Subsequent anomaly detection and thresholding experiments execute in seconds without loading raw time series again.
3. **Multi-Model Parallelism**:
   MCIF trains separate Isolation Forests per class. Because each class subset is relatively small, fitting all 12 trees takes under 15 seconds on a standard multi-core laptop CPU.
