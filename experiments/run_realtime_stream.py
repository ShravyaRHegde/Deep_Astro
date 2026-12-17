"""Real-Time Alert Stream Experiment Runner for Deep_Astro (Stage 7).

Connects the pre-trained astromcad GRU encoder (`HostClassifier.h5`, with fallback
to `src/models/encoder.py`) to the RealTimeAlertStream simulator and tracks
MCIF + Adaptive anomaly scores A(z_s, t) at 1-day intervals from -30 to +70 days
relative to trigger.

Usage:
    python experiments/run_realtime_stream.py

Outputs:
    results/realtime_trajectories.csv
    figures/realtime_anomaly_trajectories.png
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

from src.anomaly.detectors import MultiClassIsolationForest
from src.streaming.alert_stream import (
    RealTimeAlertStream,
    build_or_load_streaming_encoder,
    compute_first_detection_day,
    normalize_light_curve_time,
    truncate_light_curve_at_day,
)
from src.thresholding.adaptive import ClusterStandardizedScorer


def _simulate_transient_light_curve(
    rng: np.random.RandomState,
    cls_name: str,
    ntimesteps: int = 656,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Generates a realistic multi-passband light curve spanning [-30, +70] days relative to trigger.

    Returns:
        (lc_padded, obs_days_padded, context, peak_day)
    """
    # Irregular ZTF-like cadence (~2-4 day spacing, with sparse pre-trigger coverage)
    pre_days = np.sort(rng.uniform(-29.0, -0.5, size=rng.randint(6, 12)))
    post_days = np.sort(rng.uniform(0.5, 69.5, size=rng.randint(24, 38)))
    obs_days = np.concatenate([pre_days, post_days])
    seq_len = len(obs_days)

    wavelengths = rng.choice([0.4827, 0.6233], size=seq_len)  # ZTF g and r

    if cls_name == "SNIa":
        peak_day = float(rng.uniform(12.0, 18.0))
        redshift = float(rng.uniform(0.05, 0.25))
        signal = 1.6 * np.where(
            obs_days < peak_day,
            np.exp(-((obs_days - peak_day) ** 2) / 90.0),
            np.exp(-((obs_days - peak_day) ** 2) / 380.0),
        )
        signal = np.where(obs_days < -5.0, 0.02, signal)
    elif cls_name == "SNII":
        peak_day = float(rng.uniform(8.0, 14.0))
        redshift = float(rng.uniform(0.02, 0.18))
        rise = 1.0 / (1.0 + np.exp(-0.55 * (obs_days - 1.0)))
        plateau = np.exp(-0.014 * np.maximum(0.0, obs_days - peak_day))
        signal = np.where(obs_days < -3.0, 0.02, 1.2 * rise * plateau)
    elif cls_name == "SNIb":
        peak_day = float(rng.uniform(10.0, 16.0))
        redshift = float(rng.uniform(0.03, 0.20))
        signal = 1.1 * np.exp(-((obs_days - peak_day) ** 2) / 160.0)
        signal = np.where(obs_days < -4.0, 0.02, signal)
    elif cls_name == "SLSN-I":
        peak_day = float(rng.uniform(28.0, 40.0))
        redshift = float(rng.uniform(0.25, 0.65))
        signal = 2.6 * np.exp(-((obs_days - peak_day) ** 2) / 700.0)
        signal = np.where(obs_days < -10.0, 0.03, signal)
    elif cls_name == "AGN":
        peak_day = float(rng.uniform(15.0, 50.0))
        redshift = float(rng.uniform(0.10, 0.80))
        signal = 0.7 + 0.35 * np.sin(0.15 * obs_days + rng.uniform(0, 6.28))
    elif cls_name == "Kilonova":
        # Ultra-fast blue-to-red kilonova peaking within ~2-4 days post-trigger
        peak_day = float(rng.uniform(2.0, 4.0))
        redshift = float(rng.uniform(0.008, 0.04))
        signal = np.where(
            obs_days < -0.5,
            0.01,
            4.8 * np.exp(-((obs_days - peak_day) ** 2) / 9.0),
        )
    elif cls_name == "CaRT":
        # Faint, rapid Calcium-Rich Transient peaking ~5-7 days post-trigger
        peak_day = float(rng.uniform(5.0, 7.0))
        redshift = float(rng.uniform(0.01, 0.05))
        signal = np.where(
            obs_days < -1.0,
            0.01,
            2.9 * np.exp(-((obs_days - peak_day) ** 2) / 22.0) * (1.0 + 0.4 * (wavelengths > 0.55)),
        )
    elif cls_name == "PISN":
        # Extreme Pair-Instability Supernova: bright, broad, high-redshift
        peak_day = float(rng.uniform(24.0, 32.0))
        redshift = float(rng.uniform(0.45, 0.90))
        signal = np.where(
            obs_days < -8.0,
            0.02,
            6.5 * np.exp(-((obs_days - peak_day) ** 2) / 950.0),
        )
    elif cls_name == "uLens-BSR":
        # Binary microlensing double-spike anomaly
        peak_day = float(rng.uniform(14.0, 20.0))
        redshift = float(rng.uniform(0.0, 0.01))
        signal = (
            3.8 * np.exp(-((obs_days - 3.0) ** 2) / 14.0)
            + 5.2 * np.exp(-((obs_days - peak_day) ** 2) / 18.0)
        )
    else:
        raise ValueError(f"Unsupported class: {cls_name}")

    err = np.full(seq_len, 0.06, dtype=np.float32)
    flux = (signal + rng.normal(0.0, 0.05, size=seq_len)).astype(np.float32)
    t_norm = normalize_light_curve_time(obs_days, redshift=redshift)

    lc = np.zeros((ntimesteps, 4), dtype=np.float32)
    lc[:seq_len, 0] = flux
    lc[:seq_len, 1] = err
    lc[:seq_len, 2] = t_norm
    lc[:seq_len, 3] = wavelengths.astype(np.float32)

    obs_days_pad = np.full(ntimesteps, np.inf, dtype=np.float32)
    obs_days_pad[:seq_len] = obs_days.astype(np.float32)

    ebv = float(rng.uniform(0.01, 0.12))
    context = np.array([ebv, redshift], dtype=np.float32)
    return lc, obs_days_pad, context, peak_day


def _sample_split(
    classes: list[str],
    n_per_class: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    lcs, days_arr, ctxs, labels, peaks = [], [], [], [], []
    for c in classes:
        for _ in range(n_per_class):
            lc, obs_d, ctx, pk = _simulate_transient_light_curve(rng, c)
            lcs.append(lc)
            days_arr.append(obs_d)
            ctxs.append(ctx)
            labels.append(c)
            peaks.append(pk)
    return (
        np.array(lcs, dtype=np.float32),
        np.array(days_arr, dtype=np.float32),
        np.array(ctxs, dtype=np.float32),
        np.array(labels),
        np.array(peaks, dtype=np.float32),
    )


def run_realtime_stream():
    import tensorflow as tf
    from src.models.encoder import extract_latent_space
    from src.visualization.plots import plot_realtime_trajectories

    tf.keras.utils.set_random_seed(42)

    print("=" * 84)
    print("       DEEP_ASTRO - STAGE 7: REAL-TIME ALERT STREAM & SEQUENTIAL GRU PIPELINE")
    print("=" * 84)

    # 1. Load pre-trained astromcad GRU weights (HostClassifier.h5)
    model, latent_layer_name, astromcad_classes, source = build_or_load_streaming_encoder(
        prefer_pretrained=True,
        use_host=True,
    )
    print(f"[Step 1] Loaded GRU encoder: {source} (latent='{latent_layer_name}', params={model.count_params():,})")

    # 2. Phase-augmented domain calibration on common ZTF classes so partial normal light curves remain in-distribution
    common_classes = sorted(["SNIa", "SNII", "SNIb", "SLSN-I", "AGN"])
    lc_train_full, days_train_full, ctx_train, y_train, _ = _sample_split(common_classes, n_per_class=35, seed=42)
    lc_val_full, days_val_full, ctx_val, y_val, _ = _sample_split(common_classes, n_per_class=20, seed=101)

    rng_aug = np.random.RandomState(42)

    def _random_phase_views(lcs, obs_days, ctxs, labels, copies_per_event: int = 2):
        out_lc, out_ctx, out_y = [], [], []
        for i in range(len(lcs)):
            # Include full curve + partial post-trigger phase snapshot
            cutoffs = [70.0] + list(rng_aug.uniform(3.0, 45.0, size=copies_per_event - 1))
            for cutoff in cutoffs:
                trunc, _ = truncate_light_curve_at_day(lcs[i], obs_days[i], float(cutoff))
                out_lc.append(trunc)
                out_ctx.append(ctxs[i])
                out_y.append(labels[i])
        return np.array(out_lc, dtype=np.float32), np.array(out_ctx, dtype=np.float32), np.array(out_y)

    lc_tr_aug, ctx_tr_aug, y_tr_aug = _random_phase_views(
        lc_train_full, days_train_full, ctx_train, y_train, copies_per_event=2
    )
    lc_val_aug, ctx_val_aug, y_val_aug = _random_phase_views(
        lc_val_full, days_val_full, ctx_val, y_val, copies_per_event=2
    )

    # Map our 5 common classes into the 12-class astromcad output head for warm-started adaptation
    class_to_head_idx = {c: astromcad_classes.index(c) for c in common_classes}
    y_tr_onehot = np.eye(model.output_shape[-1], dtype=np.float32)[
        [class_to_head_idx[c] for c in y_tr_aug]
    ]

    print("[Step 2] Phase-augmented adaptation of pre-trained GRU weights (6 epochs)...")
    model.fit(
        [lc_tr_aug, ctx_tr_aug],
        y_tr_onehot,
        epochs=6,
        batch_size=32,
        shuffle=True,
        verbose=0,
    )

    print("[Step 3] Extracting 100D latent space & calibrating MCIF + ClusterStandardizedScorer...")
    z_train = extract_latent_space(model, [lc_tr_aug, ctx_tr_aug], latent_layer_name=latent_layer_name)
    z_val = extract_latent_space(model, [lc_val_aug, ctx_val_aug], latent_layer_name=latent_layer_name)

    mcif = MultiClassIsolationForest(n_estimators=150, random_state=42).fit(z_train, y_tr_aug)
    val_matrix = mcif.score_per_class(z_val)
    adaptive = ClusterStandardizedScorer().fit(val_matrix, y_val_aug, mcif.classes)

    val_raw = np.min(val_matrix, axis=1)
    val_adapt = adaptive.score(val_matrix)
    threshold_raw = float(np.percentile(val_raw, 95))
    threshold_adapt = float(np.percentile(val_adapt, 95))
    print(f"  Calibrated 95th-percentile thresholds -> Raw MCIF: {threshold_raw:+.4f} | Adaptive z: {threshold_adapt:+.4f}")

    # 3. Build test alert stream: common normals + unseen rare anomalies
    test_specs = [
        ("SNIa", False, 2),
        ("SNII", False, 2),
        ("SNIb", False, 2),
        ("Kilonova", True, 3),
        ("CaRT", True, 3),
        ("PISN", True, 3),
        ("uLens-BSR", True, 3),
    ]
    rng_test = np.random.RandomState(2026)
    lc_list, days_list, ctx_list, ids_list, cls_list, anom_list, peak_list = [], [], [], [], [], [], []

    for cls_name, is_anom, count in test_specs:
        for k in range(1, count + 1):
            lc, obs_d, ctx, pk = _simulate_transient_light_curve(rng_test, cls_name)
            lc_list.append(lc)
            days_list.append(obs_d)
            ctx_list.append(ctx)
            ids_list.append(f"{cls_name}_{k}")
            cls_list.append(cls_name)
            anom_list.append(is_anom)
            peak_list.append(pk)

    lc_test = np.array(lc_list, dtype=np.float32)
    days_test = np.array(days_list, dtype=np.float32)
    ctx_test = np.array(ctx_list, dtype=np.float32)

    # 4. Stream alerts day-by-day from -30 to +70 days relative to trigger
    print("\n[Step 3] Streaming alerts at 1-day intervals from Day -30 to Day +70 (101 epochs/event)...")
    streamer = RealTimeAlertStream(
        encoder_model=model,
        latent_layer_name=latent_layer_name,
        mcif_detector=mcif,
        adaptive_scorer=adaptive,
        use_host_context=True,
    )
    traj_df = streamer.stream_trajectories(
        lc_events=lc_test,
        obs_days_events=days_test,
        ctx_events=ctx_test,
        event_ids=ids_list,
        true_classes=cls_list,
        is_anomaly=anom_list,
        peak_days=peak_list,
        days_grid=range(-30, 71),
        threshold_raw=threshold_raw,
        threshold_adaptive=threshold_adapt,
    )

    results_path = PROJECT_ROOT / "results" / "realtime_trajectories.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    traj_df.to_csv(results_path, index=False)

    # 5. Report Early Detection Lead Times (post-trigger window: day >= 0)
    print("\n[Step 4] Early Detection Summary (Post-Trigger Window Day 0..+70, Threshold: Adaptive z > {:.2f}):".format(threshold_adapt))
    print("-" * 84)
    print(f"{'Event ID':<14} | {'Type':<10} | {'Peak Day':<8} | {'1st Flag Day':<12} | {'Lead vs Peak':<12} | {'Max Post-0 z'}")
    print("-" * 84)
    for eid in ids_list:
        sub = traj_df[traj_df["event_id"] == eid]
        is_anom = bool(sub["is_anomaly"].iloc[0])
        pk = float(sub["peak_day"].iloc[0])
        post = sub[sub["day_rel_trigger"] >= 0]
        first_day = compute_first_detection_day(
            post["day_rel_trigger"].values,
            post["adaptive_z_score"].values,
            threshold_adapt,
        )
        max_z = float(post["adaptive_z_score"].max())
        tag = "ANOMALY" if is_anom else "Normal"
        if first_day is not None:
            lead = pk - first_day
            lead_str = f"{lead:+.1f}d"
            first_str = f"Day {first_day:+.0f}"
        else:
            lead_str = "Not flagged"
            first_str = "Never"
        print(f"{eid:<14} | {tag:<10} | {pk:>6.1f}d  | {first_str:<12} | {lead_str:<12} | {max_z:+.2f}")

    print("-" * 84)
    fig_path = PROJECT_ROOT / "figures" / "realtime_anomaly_trajectories.png"
    plot_realtime_trajectories(
        traj_df=traj_df,
        threshold_adaptive=threshold_adapt,
        save_path=str(fig_path),
    )
    print(f"[DONE] Saved {len(traj_df):,} trajectory rows to {results_path}")
    print(f"[DONE] Saved trajectory figure to {fig_path}")


if __name__ == "__main__":
    run_realtime_stream()
