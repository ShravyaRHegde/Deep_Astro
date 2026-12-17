"""Observational Robustness & Stress-Testing Suite for Deep_Astro (Stage 5 / Objective 3).

Supports two execution modes:
- `real`: Runs tabular stress tests on `data/processed/clean_train.parquet` and `clean_test.parquet`
  for the Transient classes (`SLSN`, `SNII`, `SNIa`, `SNIbc`), matching `real_data_benchmark.py`.
- `gru`: Runs sequential light-curve & context stress tests using the Dual-Stream GRU encoder
  (`src/models/encoder.py`) and 3D/2D degradations (`simulate_cadence_dropouts`,
  `simulate_photometric_noise`, `simulate_redshift_degradation`).
- `auto` (default): Uses `real` if cleaned ZTF Parquet files are present, otherwise runs `gru`.

Usage:
    python experiments/run_stress_testing.py
    python experiments/run_stress_testing.py --mode gru

Outputs:
    results/stress_test_degradation.csv
"""

import argparse
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly.detectors import (
    GlobalIsolationForest,
    GlobalLOF,
    MultiClassIsolationForest,
    MultiClassLOF,
)
from src.evaluation.metrics import compute_auroc
from src.stress_test.degradations import (
    cadence_dropout_sweep,
    photometric_noise_sweep,
    redshift_sweep,
    simulate_cadence_dropouts,
    simulate_photometric_noise,
    simulate_redshift_degradation,
)
from src.thresholding.adaptive import ClusterStandardizedScorer

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "clean_train.parquet"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "clean_test.parquet"
RESULTS_PATH = PROJECT_ROOT / "results" / "stress_test_degradation.csv"

TRANSIENT_CLASSES = ["SLSN", "SNII", "SNIa", "SNIbc"]
CADENCE_LEVELS = [0.20, 0.40, 0.60, 0.80]
NOISE_LEVELS = [1.5, 2.0, 3.0]
REDSHIFT_FRACS = [0.25, 0.50, 0.75, 1.00]
RANDOM_STATE = 42


def _fit_and_score_detectors(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test_binary: np.ndarray,
    normal_classes: list[str],
    n_estimators: int = 150,
    n_neighbors: int = 20,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Fits all 5 benchmark detectors on latent/feature vectors and returns AUROC per model."""
    gif = GlobalIsolationForest(n_estimators=n_estimators, random_state=random_state).fit(X_train)
    glof = GlobalLOF(n_neighbors=min(n_neighbors, max(2, len(X_train) - 1))).fit(X_train)
    mcif = MultiClassIsolationForest(n_estimators=n_estimators, random_state=random_state).fit(
        X_train, y_train
    )
    mclof = MultiClassLOF(n_neighbors=n_neighbors).fit(X_train, y_train)

    adaptive = ClusterStandardizedScorer()
    adaptive.fit(mcif.score_per_class(X_val), y_val, np.array(normal_classes))

    return {
        "Global IF": round(compute_auroc(y_test_binary, gif.score(X_test)), 6),
        "Global LOF": round(compute_auroc(y_test_binary, glof.score(X_test)), 6),
        "MCIF": round(compute_auroc(y_test_binary, mcif.score(X_test)), 6),
        "MCLOF": round(compute_auroc(y_test_binary, mclof.score(X_test)), 6),
        "MCIF+Adapt": round(compute_auroc(y_test_binary, adaptive.score(mcif.score_per_class(X_test))), 6),
    }


def _record_rows(
    degradation_type: str,
    level_label: str,
    target_class: str,
    aurocs: dict[str, float],
    baseline_best: float,
    mode_tag: str,
) -> dict:
    best_model = max(aurocs, key=aurocs.get)
    best_auroc = aurocs[best_model]
    delta = round(best_auroc - baseline_best, 6)
    print(
        f"  {target_class:<12} | GIF={aurocs['Global IF']:.4f} | GLOF={aurocs['Global LOF']:.4f} "
        f"| MCIF={aurocs['MCIF']:.4f} | MCLOF={aurocs['MCLOF']:.4f} | MCIF+Adapt={aurocs['MCIF+Adapt']:.4f} "
        f"| Best={best_model} ({delta:+.4f})"
    )
    return {
        "mode": mode_tag,
        "degradation_type": degradation_type,
        "level": level_label,
        "anomaly_class": target_class,
        "auroc_global_if": aurocs["Global IF"],
        "auroc_global_lof": aurocs["Global LOF"],
        "auroc_mcif": aurocs["MCIF"],
        "auroc_mclof": aurocs["MCLOF"],
        "auroc_mcif_adaptive": aurocs["MCIF+Adapt"],
        "best_model": best_model,
        "best_auroc": best_auroc,
        "delta_vs_baseline": delta,
    }


# ---------------------------------------------------------------------------
# Mode 1: Real ZTF Tabular Stress Test (when clean_train/test.parquet exist)
# ---------------------------------------------------------------------------


def _photometric_feature_indices(feature_cols: list[str]) -> list[int]:
    """Selects photometric/variability columns from the 186 ZTF features by name."""
    phot_prefixes = (
        "g-r", "MHPS_", "iqr_", "Amplitude_", "Mean_", "Std_", "MedianAbsDev_",
        "PercentAmplitude_", "Q31_", "SPM_", "GP_DRW_", "Harmonics_", "first_mag_",
        "mean_mag_", "min_mag_", "delta_mag_", "dmag_",
    )
    indices = [i for i, col in enumerate(feature_cols) if col.startswith(phot_prefixes)]
    return indices if indices else list(range(min(90, len(feature_cols))))


def run_real_tabular_stress_test(max_train_per_class: int = 1500) -> pd.DataFrame:
    """Runs stress testing on cleaned ZTF ALeRCE Transient features."""
    print("[MODE: real] Loading pre-scaled ZTF Transient datasets...")
    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)

    train_trans = train_df[train_df["hierClass"] == "Transient"].copy().reset_index(drop=True)
    test_trans = test_df[test_df["hierClass"] == "Transient"].copy().reset_index(drop=True)

    meta_cols = ["oid", "classALeRCE", "hierClass"]
    feature_cols = [
        c for c in train_trans.columns
        if c not in meta_cols and np.issubdtype(train_trans[c].dtype, np.number)
    ]
    phot_indices = _photometric_feature_indices(feature_cols)
    redshift_cols = [i for i, c in enumerate(feature_cols) if "redshift" in c.lower()]

    rows = []
    for outlier_class in TRANSIENT_CLASSES:
        normal_classes = [c for c in sorted(train_trans["classALeRCE"].unique()) if c != outlier_class]
        train_parts, val_parts = [], []
        for nc in normal_classes:
            nc_df = train_trans[train_trans["classALeRCE"] == nc]
            if len(nc_df) > max_train_per_class:
                nc_df = nc_df.sample(n=max_train_per_class, random_state=RANDOM_STATE)
            val_p = nc_df.sample(frac=0.2, random_state=RANDOM_STATE)
            train_p = nc_df.drop(val_p.index)
            train_parts.append(train_p)
            val_parts.append(val_p)

        train_sub = pd.concat(train_parts, ignore_index=True)
        val_sub = pd.concat(val_parts, ignore_index=True)

        X_train = train_sub[feature_cols].values
        y_train = train_sub["classALeRCE"].values
        X_val = val_sub[feature_cols].values
        y_val = val_sub["classALeRCE"].values
        X_test = test_trans[feature_cols].values
        y_test_bin = (test_trans["classALeRCE"].values == outlier_class).astype(int)

        if y_test_bin.sum() == 0:
            continue

        print(f"\n=== Target Outlier: {outlier_class} ===")
        base_aurocs = _fit_and_score_detectors(
            X_train, y_train, X_val, y_val, X_test, y_test_bin, normal_classes
        )
        base_best = max(base_aurocs.values())
        rows.append(_record_rows("baseline", "clean", outlier_class, base_aurocs, base_best, "real_ztf"))

        for level, X_test_deg in cadence_dropout_sweep(X_test, CADENCE_LEVELS, RANDOM_STATE).items():
            aurocs = _fit_and_score_detectors(
                X_train, y_train, X_val, y_val, X_test_deg, y_test_bin, normal_classes
            )
            rows.append(
                _record_rows("cadence_dropout", f"{int(level * 100)}%", outlier_class, aurocs, base_best, "real_ztf")
            )

        for scale, X_test_deg in photometric_noise_sweep(
            X_test, NOISE_LEVELS, feature_indices=phot_indices, random_state=RANDOM_STATE
        ).items():
            aurocs = _fit_and_score_detectors(
                X_train, y_train, X_val, y_val, X_test_deg, y_test_bin, normal_classes
            )
            rows.append(
                _record_rows("photometric_noise", f"x{scale}", outlier_class, aurocs, base_best, "real_ztf")
            )

        if redshift_cols:
            for frac, X_test_deg in redshift_sweep(
                X_test, REDSHIFT_FRACS, redshift_col=redshift_cols[0], random_state=RANDOM_STATE
            ).items():
                aurocs = _fit_and_score_detectors(
                    X_train, y_train, X_val, y_val, X_test_deg, y_test_bin, normal_classes
                )
                rows.append(
                    _record_rows("redshift_removal", f"{int(frac * 100)}%_missing", outlier_class, aurocs, base_best, "real_ztf")
                )

    if not redshift_cols:
        print("\n[NOTE] ZTF 186-feature Parquet does not include host redshift; use `--mode gru` for redshift degradation.")

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Mode 2: Sequential Dual-Stream GRU Stress Test (light curves + context)
# ---------------------------------------------------------------------------


def _generate_gru_stress_dataset(random_state: int = RANDOM_STATE):
    """Generates multi-passband light curves (N, 656, 4) and context [ebv, redshift] (N, 2)."""
    rng = np.random.RandomState(random_state)
    common_classes = ["SNIa", "SNII", "SNIbc"]
    anom_classes = ["SLSN", "Kilonova"]

    def _sample_one(cls_name: str):
        seq_len = int(rng.randint(50, 100))
        t = np.linspace(0.0, 1.0, seq_len)
        wavelength = rng.choice([0.4827, 0.6233], size=seq_len)

        if cls_name == "SNIa":
            flux = 2.0 * np.exp(-((t - 0.25) ** 2) / 0.015)
            redshift = rng.uniform(0.05, 0.20)
        elif cls_name == "SNII":
            rise = 1.0 / (1.0 + np.exp(-25.0 * (t - 0.15)))
            plateau = np.exp(-1.5 * np.maximum(0.0, t - 0.20))
            flux = 1.6 * rise * plateau
            redshift = rng.uniform(0.02, 0.15)
        elif cls_name == "SNIbc":
            flux = 1.4 * np.exp(-((t - 0.30) ** 2) / 0.025)
            redshift = rng.uniform(0.03, 0.18)
        elif cls_name == "SLSN":
            flux = 3.2 * np.exp(-((t - 0.45) ** 2) / 0.08)
            redshift = rng.uniform(0.25, 0.60)
        elif cls_name == "Kilonova":
            flux = 5.0 * np.exp(-((t - 0.18) ** 2) / 0.0015)
            redshift = rng.uniform(0.01, 0.05)
        else:
            raise ValueError(f"Unknown class: {cls_name}")

        err = np.full(seq_len, 0.08, dtype=np.float32)
        flux = flux + rng.normal(0.0, err)

        lc = np.zeros((656, 4), dtype=np.float32)
        lc[:seq_len, 0] = flux
        lc[:seq_len, 1] = err
        lc[:seq_len, 2] = t
        lc[:seq_len, 3] = wavelength
        ctx = np.array([rng.uniform(0.01, 0.12), redshift], dtype=np.float32)
        return lc, ctx

    def _build_split(classes: list[str], n_per_class: int):
        lcs, ctxs, labels = [], [], []
        for c in classes:
            for _ in range(n_per_class):
                lc, ctx = _sample_one(c)
                lcs.append(lc)
                ctxs.append(ctx)
                labels.append(c)
        return np.array(lcs, dtype=np.float32), np.array(ctxs, dtype=np.float32), np.array(labels)

    lc_train, ctx_train, y_train = _build_split(common_classes, 80)
    lc_val, ctx_val, y_val = _build_split(common_classes, 25)
    lc_norm_test, ctx_norm_test, y_norm_test = _build_split(common_classes, 40)
    lc_anom_test, ctx_anom_test, y_anom_test = _build_split(anom_classes, 20)

    lc_test = np.concatenate([lc_norm_test, lc_anom_test], axis=0)
    ctx_test = np.concatenate([ctx_norm_test, ctx_anom_test], axis=0)
    y_test = np.concatenate([y_norm_test, y_anom_test], axis=0)

    return (
        lc_train, ctx_train, y_train,
        lc_val, ctx_val, y_val,
        lc_test, ctx_test, y_test,
        common_classes, anom_classes,
    )


def run_gru_stress_test() -> pd.DataFrame:
    """Runs stress testing through the Dual-Stream GRU Encoder & 100D latent space."""
    import tensorflow as tf
    from src.models.encoder import build_transient_encoder, extract_latent_space

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    print("[MODE: gru] Building Dual-Stream GRU Encoder & multi-passband light-curve dataset...")

    (
        lc_train, ctx_train, y_train,
        lc_val, ctx_val, y_val,
        lc_test, ctx_test, y_test,
        common_classes, anom_classes,
    ) = _generate_gru_stress_dataset(RANDOM_STATE)

    class_to_idx = {c: i for i, c in enumerate(common_classes)}
    y_train_onehot = np.eye(len(common_classes), dtype=np.float32)[[class_to_idx[c] for c in y_train]]

    encoder_model = build_transient_encoder(
        latent_dim=100,
        ntimesteps=656,
        num_classes=len(common_classes),
        contextual_features=2,
        n_features=4,
    )
    print("[MODE: gru] Training GRU on common classes (8 epochs)...")
    encoder_model.fit([lc_train, ctx_train], y_train_onehot, epochs=8, batch_size=32, shuffle=True, verbose=0)

    z_train = extract_latent_space(encoder_model, [lc_train, ctx_train])
    z_val = extract_latent_space(encoder_model, [lc_val, ctx_val])
    z_test_clean = extract_latent_space(encoder_model, [lc_test, ctx_test])

    # Pre-fit detectors once on clean training embeddings (simulating deployed survey monitor)
    gif = GlobalIsolationForest(n_estimators=150, random_state=RANDOM_STATE).fit(z_train)
    glof = GlobalLOF(n_neighbors=20).fit(z_train)
    mcif = MultiClassIsolationForest(n_estimators=150, random_state=RANDOM_STATE).fit(z_train, y_train)
    mclof = MultiClassLOF(n_neighbors=20).fit(z_train, y_train)
    adaptive = ClusterStandardizedScorer().fit(mcif.score_per_class(z_val), y_val, np.array(common_classes))

    def _eval_embeddings(z_eval: np.ndarray, anom_cls: str) -> dict[str, float]:
        # Keep all normal test events + the target anomaly class events
        mask = np.isin(y_test, common_classes) | (y_test == anom_cls)
        z_sub = z_eval[mask]
        y_bin = (y_test[mask] == anom_cls).astype(int)
        return {
            "Global IF": round(compute_auroc(y_bin, gif.score(z_sub)), 6),
            "Global LOF": round(compute_auroc(y_bin, glof.score(z_sub)), 6),
            "MCIF": round(compute_auroc(y_bin, mcif.score(z_sub)), 6),
            "MCLOF": round(compute_auroc(y_bin, mclof.score(z_sub)), 6),
            "MCIF+Adapt": round(compute_auroc(y_bin, adaptive.score(mcif.score_per_class(z_sub))), 6),
        }

    baseline_best_map = {}
    rows = []

    print("\n== BASELINE (Clean Light Curves & Exact Redshift) ==")
    for anom_cls in anom_classes:
        aurocs = _eval_embeddings(z_test_clean, anom_cls)
        baseline_best_map[anom_cls] = max(aurocs.values())
        rows.append(_record_rows("baseline", "clean", anom_cls, aurocs, baseline_best_map[anom_cls], "gru_sequential"))

    print("\n== EXPERIMENT A: Cadence Dropout (20% - 80%) ==")
    for drop_frac in CADENCE_LEVELS:
        print(f"[Level: {int(drop_frac * 100)}% dropout]")
        lc_deg = simulate_cadence_dropouts(lc_test, dropout_fraction=drop_frac, random_state=RANDOM_STATE)
        z_deg = extract_latent_space(encoder_model, [lc_deg, ctx_test])
        for anom_cls in anom_classes:
            aurocs = _eval_embeddings(z_deg, anom_cls)
            rows.append(
                _record_rows("cadence_dropout", f"{int(drop_frac * 100)}%", anom_cls, aurocs, baseline_best_map[anom_cls], "gru_sequential")
            )

    print("\n== EXPERIMENT B: Photometric Noise Escalation (x1.5 - x3.0) ==")
    for mult in NOISE_LEVELS:
        print(f"[Level: x{mult} noise]")
        lc_deg = simulate_photometric_noise(lc_test, noise_multiplier=mult, random_state=RANDOM_STATE)
        z_deg = extract_latent_space(encoder_model, [lc_deg, ctx_test])
        for anom_cls in anom_classes:
            aurocs = _eval_embeddings(z_deg, anom_cls)
            rows.append(
                _record_rows("photometric_noise", f"x{mult}", anom_cls, aurocs, baseline_best_map[anom_cls], "gru_sequential")
            )

    print("\n== EXPERIMENT C: Host Redshift Degradation (photo_z & 25%-100% missing) ==")
    ctx_photoz = simulate_redshift_degradation(ctx_test, mode="photo_z", scatter_factor=0.05, random_state=RANDOM_STATE)
    z_photoz = extract_latent_space(encoder_model, [lc_test, ctx_photoz])
    print("[Level: photo_z (sigma=0.05*(1+z))]")
    for anom_cls in anom_classes:
        aurocs = _eval_embeddings(z_photoz, anom_cls)
        rows.append(
            _record_rows("redshift_removal", "photo_z", anom_cls, aurocs, baseline_best_map[anom_cls], "gru_sequential")
        )

    for frac in REDSHIFT_FRACS:
        print(f"[Level: {int(frac * 100)}% no_z]")
        ctx_deg = simulate_redshift_degradation(ctx_test, mode="no_z", fraction=frac, random_state=RANDOM_STATE)
        z_deg = extract_latent_space(encoder_model, [lc_test, ctx_deg])
        for anom_cls in anom_classes:
            aurocs = _eval_embeddings(z_deg, anom_cls)
            rows.append(
                _record_rows("redshift_removal", f"{int(frac * 100)}%_missing", anom_cls, aurocs, baseline_best_map[anom_cls], "gru_sequential")
            )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Deep_Astro Stage 5 Stress-Testing Suite")
    parser.add_argument(
        "--mode",
        choices=["auto", "real", "gru"],
        default="auto",
        help="Execution mode: 'real' (ZTF Parquet), 'gru' (Dual-Stream GRU sequential), or 'auto'.",
    )
    args = parser.parse_args()

    print("=" * 84)
    print("        Deep_Astro - Stage 5: Observational Robustness & Stress-Testing Suite")
    print("=" * 84)

    mode = args.mode
    if mode == "auto":
        mode = "real" if (TRAIN_PATH.exists() and TEST_PATH.exists()) else "gru"

    if mode == "real":
        if not (TRAIN_PATH.exists() and TEST_PATH.exists()):
            raise FileNotFoundError(
                f"Real ZTF Parquet files not found at {TRAIN_PATH} and {TEST_PATH}. "
                "Run src/data_cleaning.py or use `--mode gru`."
            )
        results_df = run_real_tabular_stress_test()
    else:
        results_df = run_gru_stress_test()

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_PATH, index=False)
    print(f"\n[DONE] Saved {len(results_df)} rows to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
