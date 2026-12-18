# Memory Budget & Subsampling Notes

## 1. Why We Keep RAM Usage Small

Sky survey catalogs often hold tens of thousands of multi-band light curves, which can quickly fill laptop memory if loaded as full raw arrays at once. Here is why our smaller, compressed setup works well without losing accuracy.

---

## 2. Why Smaller Subsamples Help

Throwing every row in a giant catalog at Isolation Forest or LOF does not always improve accuracy and often makes both runtime and boundaries worse:

1. **Swamping and Masking in Isolation Forests**:
   - *Swamping*: When thousands of normal points pack tightly around an outlier, the tree needs extra splits to separate it, making the outlier score look too normal.
   - *Masking*: When several outliers sit close together, a huge sample lets them hide inside the same leaf.
   - Liu et al. (2008) showed that Isolation Forests work best with **subsamples of 256 to 512 points per tree**.

2. **100D Latent Compression**:
   - Raw padded light curves are $656 \times 4$ floats per object (`2,624` values).
   - After passing through the GRU encoder, each object shrinks to **100 floats**.
   - Keeping 20,000 objects in 100D `float32` takes only:
     $$20{,}000 \times 100 \times 4\text{ bytes} \approx 8\text{ MB of RAM}$$

3. **Stratified Representative Splits**:
   - Instead of loading unbalanced slices, we preserve the real-survey rarity ratio (~12,040 common transients vs. 54 anomalies, about 223:1) and repeat evaluations across folds so metrics stay steady in under 300 MB of RAM.

---

## 3. Practical Workflow Tips

1. **Encode in Mini-Batches**: Run the GRU forward pass in batches of 128 to 256 events so TensorFlow stays well under 500 MB.
2. **Cache Latent Vectors**: Save extracted 100D embeddings (`.npz` or `.parquet`) once so downstream detector and threshold sweeps run in seconds.
3. **Fit Per-Class Trees Quickly**: Because each class has only a few hundred to a few thousand points in the training split, fitting all per-class Isolation Forests finishes in a few seconds on CPU.
