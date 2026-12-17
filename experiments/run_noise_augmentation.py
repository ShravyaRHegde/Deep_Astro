"""Before vs. After Noise-Augmented GRU Training Ablation (Objective 3).

Compares anomaly detection AUROC under degraded test conditions between:
1. Baseline GRU trained only on clean light curves & exact redshifts ("Before").
2. Robustness-Augmented GRU trained with synthetic cadence dropouts, photometric
   noise escalation, and missing/noisy redshifts ("After").

Usage:
    python experiments/run_noise_augmentation.py

Outputs:
    results/noise_augmentation_ablation.csv
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_stress_testing import _generate_gru_stress_dataset
from src.anomaly.detectors import GlobalLOF, MultiClassIsolationForest
from src.evaluation.metrics import compute_auroc
from src.models.encoder import build_transient_encoder, extract_latent_space
from src.stress_test.degradations import (
    simulate_cadence_dropouts,
    simulate_photometric_noise,
    simulate_redshift_degradation,
)
from src.thresholding.adaptive import ClusterStandardizedScorer

RESULTS_PATH = PROJECT_ROOT / "results" / "noise_augmentation_ablation.csv"
RANDOM_STATE = 42


def _build_augmented_training_set(lc_train: np.ndarray, ctx_train: np.ndarray, y_train: np.ndarray):
    """Creates a clean + degraded training mix covering cadence loss, noise, and missing z."""
    lc_drop = simulate_cadence_dropouts(lc_train, dropout_fraction=0.45, random_state=RANDOM_STATE + 1)
    lc_noise = simulate_photometric_noise(lc_train, noise_multiplier=2.2, random_state=RANDOM_STATE + 2)
    ctx_no_z = simulate_redshift_degradation(ctx_train, mode="no_z", fraction=0.5, random_state=RANDOM_STATE + 3)

    lc_aug = np.concatenate([lc_train, lc_drop, lc_noise], axis=0)
    ctx_aug = np.concatenate([ctx_train, ctx_train, ctx_no_z], axis=0)
    y_aug = np.concatenate([y_train, y_train, y_train], axis=0)
    return lc_aug, ctx_aug, y_aug


def _train_and_calibrate(
    lc_tr: np.ndarray,
    ctx_tr: np.ndarray,
    y_tr: np.ndarray,
    lc_val: np.ndarray,
    ctx_val: np.ndarray,
    y_val: np.ndarray,
    common_classes: list[str],
    epochs: int,
    seed: int,
):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    class_to_idx = {c: i for i, c in enumerate(common_classes)}
    y_onehot = np.eye(len(common_classes), dtype=np.float32)[[class_to_idx[c] for c in y_tr]]

    model = build_transient_encoder(
        latent_dim=100,
        ntimesteps=656,
        num_classes=len(common_classes),
        contextual_features=2,
        n_features=4,
    )
    model.fit([lc_tr, ctx_tr], y_onehot, epochs=epochs, batch_size=32, shuffle=True, verbose=0)

    z_tr = extract_latent_space(model, [lc_tr, ctx_tr])
    z_val = extract_latent_space(model, [lc_val, ctx_val])

    mcif = MultiClassIsolationForest(n_estimators=150, random_state=RANDOM_STATE).fit(z_tr, y_tr)
    glof = GlobalLOF(n_neighbors=20).fit(z_tr)
    adaptive = ClusterStandardizedScorer().fit(mcif.score_per_class(z_val), y_val, mcif.classes)
    return model, mcif, glof, adaptive


def run_ablation():
    print("=" * 84)
    print("   DEEP_ASTRO - OBJECTIVE 3: BEFORE vs. AFTER NOISE-AUGMENTED TRAINING ABLATION")
    print("=" * 84)

    (
        lc_train, ctx_train, y_train,
        lc_val, ctx_val, y_val,
        lc_test, ctx_test, y_test,
        common_classes, anom_classes,
    ) = _generate_gru_stress_dataset(RANDOM_STATE)

    print("[1/3] Training Baseline GRU (Clean-Only Training, 10 epochs)...")
    model_before, mcif_before, glof_before, adapt_before = _train_and_calibrate(
        lc_train, ctx_train, y_train, lc_val, ctx_val, y_val, common_classes, epochs=10, seed=RANDOM_STATE
    )

    print("[2/3] Training Augmented GRU (Cadence + Noise + Redshift Augmentation, 6 epochs)...")
    lc_tr_aug, ctx_tr_aug, y_tr_aug = _build_augmented_training_set(lc_train, ctx_train, y_train)
    lc_val_aug, ctx_val_aug, y_val_aug = _build_augmented_training_set(lc_val, ctx_val, y_val)
    model_after, mcif_after, glof_after, adapt_after = _train_and_calibrate(
        lc_tr_aug, ctx_tr_aug, y_tr_aug, lc_val_aug, ctx_val_aug, y_val_aug, common_classes, epochs=6, seed=RANDOM_STATE
    )

    conditions = [
        ("Clean Baseline", lc_test, ctx_test),
        ("40% Cadence Dropout", simulate_cadence_dropouts(lc_test, 0.40, RANDOM_STATE), ctx_test),
        ("60% Cadence Dropout", simulate_cadence_dropouts(lc_test, 0.60, RANDOM_STATE), ctx_test),
        ("2.0x Photometric Noise", simulate_photometric_noise(lc_test, 2.0, RANDOM_STATE), ctx_test),
        ("3.0x Photometric Noise", simulate_photometric_noise(lc_test, 3.0, RANDOM_STATE), ctx_test),
        ("100% Missing Redshift", lc_test, simulate_redshift_degradation(ctx_test, mode="no_z", fraction=1.0, random_state=RANDOM_STATE)),
    ]

    print("\n[3/3] Evaluating Before vs. After across degraded test conditions:")
    print("-" * 84)
    print(f"{'Condition':<24} | {'Class':<9} | {'Before (MCIF+Ad)':<16} | {'After (MCIF+Ad)':<16} | {'Lift'}")
    print("-" * 84)

    rows = []
    for cond_name, lc_eval, ctx_eval in conditions:
        z_before = extract_latent_space(model_before, [lc_eval, ctx_eval])
        z_after = extract_latent_space(model_after, [lc_eval, ctx_eval])

        for anom_cls in anom_classes:
            mask = np.isin(y_test, common_classes) | (y_test == anom_cls)
            y_bin = (y_test[mask] == anom_cls).astype(int)

            # Evaluate MCIF, Adaptive MCIF, and Global LOF before & after
            before_mcif = compute_auroc(y_bin, mcif_before.score(z_before[mask]))
            after_mcif = compute_auroc(y_bin, mcif_after.score(z_after[mask]))

            before_adapt = compute_auroc(y_bin, adapt_before.score(mcif_before.score_per_class(z_before[mask])))
            after_adapt = compute_auroc(y_bin, adapt_after.score(mcif_after.score_per_class(z_after[mask])))

            before_glof = compute_auroc(y_bin, glof_before.score(z_before[mask]))
            after_glof = compute_auroc(y_bin, glof_after.score(z_after[mask]))

            before_best = max(before_mcif, before_adapt, before_glof)
            after_best = max(after_mcif, after_adapt, after_glof)
            delta_adapt = after_adapt - before_adapt
            delta_best = after_best - before_best

            print(
                f"{cond_name:<24} | {anom_cls:<9} | {before_adapt:<16.4f} | {after_adapt:<16.4f} | {delta_adapt:+.4f}"
            )
            rows.append(
                {
                    "condition": cond_name,
                    "anomaly_class": anom_cls,
                    "before_mcif": round(before_mcif, 6),
                    "after_mcif": round(after_mcif, 6),
                    "before_mcif_adaptive": round(before_adapt, 6),
                    "after_mcif_adaptive": round(after_adapt, 6),
                    "before_global_lof": round(before_glof, 6),
                    "after_global_lof": round(after_glof, 6),
                    "before_best": round(before_best, 6),
                    "after_best": round(after_best, 6),
                    "delta_mcif_adaptive": round(delta_adapt, 6),
                    "delta_best": round(delta_best, 6),
                }
            )

    df = pd.DataFrame(rows)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_PATH, index=False)
    print("-" * 84)
    print(f"[DONE] Saved {len(df)} ablation rows to {RESULTS_PATH}")


if __name__ == "__main__":
    run_ablation()
