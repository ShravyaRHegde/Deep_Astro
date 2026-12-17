# Benchmark Results: Full 14-Class Real-Data Evaluation

This document details the experimental results obtained from evaluating anomaly detection algorithms on the clean ZTF ALeRCE real-data benchmark across all 14 astronomical transient and variable classes.

---

## 1. Comprehensive AUROC Results (One-vs-Rest Evaluation)

| Category | Outlier Class | Global IF | Global LOF (Our Base) | MCIF (Paper Baseline) | MCLOF (Our Extension) | MCIF + Adaptive (Obj 1) | Winning Method |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Transient** | **SLSN** | 0.6593 | **0.6960** | 0.5395 | 0.6217 | 0.5262 | **Global LOF** |
| | **SNII** | **0.7804** | 0.7448 | 0.7542 | 0.5652 | 0.6997 | **Global IF** |
| | **SNIa** | 0.4032 | 0.3973 | **0.4535** | 0.4378 | 0.4455 | **MCIF** |
| | **SNIbc** | 0.5969 | 0.6226 | **0.6466** | 0.6042 | 0.6444 | **MCIF** |
| **Stochastic**| **AGN** | 0.5178 | **0.6013** | 0.5675 | 0.5570 | 0.5319 | **Global LOF** |
| | **Blazar** | 0.6277 | 0.5822 | 0.6787 | 0.5097 | **0.6850** | **MCIF + Adaptive** |
| | **CV/Nova** | **0.9521** | 0.8323 | 0.9413 | 0.8304 | 0.9472 | **Global IF** |
| | **QSO** | **0.5744** | 0.4767 | 0.5418 | 0.4647 | 0.5172 | **Global IF** |
| | **YSO** | **0.8627** | 0.6708 | 0.7336 | 0.5411 | 0.7673 | **Global IF** |
| **Periodic** | **CEP** | 0.4418 | 0.4643 | **0.6344** | 0.4503 | 0.6334 | **MCIF** |
| | **DSCT** | 0.3961 | 0.4359 | **0.4731** | 0.4080 | 0.4692 | **MCIF** |
| | **E** | 0.4980 | 0.6013 | **0.6184** | 0.5144 | 0.6142 | **MCIF** |
| | **LPV** | 0.9835 | 0.8988 | 0.9825 | 0.8666 | **0.9840** | **MCIF + Adaptive** |
| | **RRL** | 0.4594 | 0.4909 | **0.5437** | 0.3696 | 0.5265 | **MCIF** |

---

## 2. Summary Statistics & Analysis

### Mean AUROC Across All 14 Classes:
* **MCIF (Base Paper)**: **0.6506** (Highest overall mean)
* **MCIF + Adaptive (Obj 1)**: **0.6423**
* **Global Isolation Forest**: **0.6252**
* **Global LOF (Our Base)**: **0.6082**
* **MCLOF (Our Extension)**: **0.5529**

### Model Win Distribution (14 Classes Total):
* **MCIF**: **6 wins** (SNIa, SNIbc, CEP, DSCT, E, RRL)
* **Global IF**: **4 wins** (SNII, CV/Nova, QSO, YSO)
* **Global LOF**: **2 wins** (SLSN, AGN)
* **MCIF + Adaptive**: **2 wins** (Blazar, LPV)

---

## 3. Main Takeaways

1. **Where MCIF works best**:
   MCIF performs best on multi-subtype **Periodic stars** (CEP, DSCT, E, RRL). Because periodic classes split into tight subgroups with distinct light-curve shapes, fitting a separate forest per class works much better than pooling everything into one global forest.
2. **Where density-based LOF wins**:
   On diffuse, low-density classes like **SLSN** (`0.6960`) and **AGN** (`0.6013`), Global LOF beat all Isolation Forest variants because reachability density handles spread-out outliers better than axis-aligned splits.
3. **Where adaptive thresholding helps**:
   For classes with wide internal variance such as **Blazar** (`0.6850`) and **LPV** (`0.9840`), standardizing scores per cluster ($z = \frac{\text{score} - \mu}{\sigma}$) produced the top AUROC across all five methods.
