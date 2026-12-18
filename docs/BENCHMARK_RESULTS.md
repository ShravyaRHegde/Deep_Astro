# 14-Class ZTF Benchmark Results

Results from evaluating all five anomaly detectors on the cleaned ZTF ALeRCE real-data test split across 14 transient, stochastic, and periodic classes.

---

## 1. One-vs-Rest AUROC by Class

| Category | Outlier Class | Global IF | Global LOF | MCIF (Paper) | MCLOF (Ours) | MCIF + Adaptive | Best Method |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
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

## 2. Overall Numbers

### Mean AUROC Across All 14 Classes
* **MCIF (Base Paper)**: **0.6506**
* **MCIF + Adaptive**: **0.6423**
* **Global Isolation Forest**: **0.6252**
* **Global LOF**: **0.6082**
* **MCLOF**: **0.5529**

### Class Wins (out of 14)
* **MCIF**: **6 wins** (`SNIa`, `SNIbc`, `CEP`, `DSCT`, `E`, `RRL`)
* **Global IF**: **4 wins** (`SNII`, `CV/Nova`, `QSO`, `YSO`)
* **Global LOF**: **2 wins** (`SLSN`, `AGN`)
* **MCIF + Adaptive**: **2 wins** (`Blazar`, `LPV`)

---

## 3. What These Numbers Tell Us

1. **MCIF leads on periodic stars (`CEP`, `DSCT`, `E`, `RRL`)**: Periodic variables form tight clusters around specific periods and harmonic shapes. Fitting one Isolation Forest per class preserves those boundaries instead of blurring them together.
2. **Global LOF beats trees on diffuse classes (`SLSN`: `0.6960`, `AGN`: `0.6013`)**: Spread-out light curves lack crisp axis-aligned boundaries, so local neighbor density works better than tree splits.
3. **Adaptive thresholding helps wide-variance classes (`Blazar`: `0.6850`, `LPV`: `0.9840`)**: Scaling each raw score by its nearest cluster's mean and standard deviation pulls high-variance classes onto a common ruler.
