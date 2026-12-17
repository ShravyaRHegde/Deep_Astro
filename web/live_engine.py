"""Live ML Inference Engine for the DeepAstro Dynamic Presentation UI.

Provides real-time execution of:
1. Live "What-If" observational stress & threshold simulations (POST /api/simulate)
2. Per-class MCIF similarity breakdown at every epoch
3. Custom transient generator & CSV upload scoring (POST /api/custom_transient)
4. Live survey alert triage feed scoring (GET /api/triage_batch)
"""

from __future__ import annotations

import os
import pickle
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from experiments.run_realtime_stream import _simulate_transient_light_curve
from src.anomaly.detectors import MultiClassIsolationForest
from src.streaming.alert_stream import (
    ASTROMCAD_CLASSES,
    build_or_load_streaming_encoder,
    normalize_light_curve_time,
    truncate_light_curve_at_day,
)
from src.stress_test.degradations import (
    simulate_cadence_dropouts,
    simulate_photometric_noise,
    simulate_redshift_degradation,
)
from src.thresholding.adaptive import ClusterStandardizedScorer

COMMON_CLASSES = sorted(["SNIa", "SNII", "SNIb", "SLSN-I", "AGN"])
ALL_SURVEY_CLASSES = COMMON_CLASSES + ["Kilonova", "CaRT", "PISN", "uLens-BSR"]
CACHE_DIR = Path(tempfile.gettempdir()) / "deep_astro_dynamic_cache_v1"


class _ModelBundle:
    """Holds one GRU encoder, its latent extractor, MCIF, and Adaptive Scorer."""

    def __init__(
        self,
        name: str,
        classifier_model,
        latent_layer_name: str,
        mcif: MultiClassIsolationForest,
        adaptive: ClusterStandardizedScorer,
        val_adapt_scores: np.ndarray,
        val_raw_scores: np.ndarray,
    ):
        from tensorflow.keras.models import Model

        self.name = name
        self.classifier = classifier_model
        self.extractor = Model(
            inputs=classifier_model.inputs,
            outputs=classifier_model.get_layer(latent_layer_name).output,
        )
        self.mcif = mcif
        self.adaptive = adaptive
        self.val_adapt_scores = val_adapt_scores
        self.val_raw_scores = val_raw_scores


class LiveDeepAstroEngine:
    """Thread-safe live ML engine backing the dynamic presentation endpoints."""

    def __init__(self) -> None:
        self._tf_lock = threading.Lock()
        self._ready = False
        self._error: Optional[str] = None
        self.bundles: Dict[str, _ModelBundle] = {}
        self.preset_events: Dict[str, dict] = {}
        self._triage_counter = 0

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def status_error(self) -> Optional[str]:
        return self._error

    def start_background_warmup(self) -> None:
        t = threading.Thread(target=self._warmup, daemon=True)
        t.start()

    def _warmup(self) -> None:
        try:
            self._build_preset_events()
            self.bundles["clean"] = self._load_or_build_bundle("clean")
            self.bundles["augmented"] = self._load_or_build_bundle("augmented")
            self._ready = True
            print("[LiveEngine] Ready (clean + augmented GRU/MCIF pipelines loaded).")
        except Exception as exc:
            self._error = str(exc)
            print(f"[LiveEngine] Warmup error: {exc}")

    def _build_preset_events(self) -> None:
        specs = [
            ("SNIa", False, 2),
            ("SNII", False, 2),
            ("SNIb", False, 2),
            ("Kilonova", True, 3),
            ("CaRT", True, 3),
            ("PISN", True, 3),
            ("uLens-BSR", True, 3),
        ]
        rng = np.random.RandomState(2026)
        for cls_name, is_anom, count in specs:
            for k in range(1, count + 1):
                lc, obs_days, ctx, peak_day = _simulate_transient_light_curve(rng, cls_name)
                eid = f"{cls_name}_{k}"
                self.preset_events[eid] = {
                    "event_id": eid,
                    "true_class": cls_name,
                    "is_anomaly": is_anom,
                    "lc": lc,
                    "obs_days": obs_days,
                    "ctx": ctx,
                    "peak_day": peak_day,
                }

    def _sample_phase_views(self, classes: List[str], n_per_class: int, seed: int, augment_noise: bool):
        rng = np.random.RandomState(seed)
        lcs, ctxs, labels = [], [], []
        for cls_name in classes:
            for _ in range(n_per_class):
                lc, obs_days, ctx, _ = _simulate_transient_light_curve(rng, cls_name)
                for cutoff in (70.0, float(rng.uniform(4.0, 42.0))):
                    trunc, _ = truncate_light_curve_at_day(lc, obs_days, cutoff)
                    lcs.append(trunc)
                    ctxs.append(ctx)
                    labels.append(cls_name)
                    if augment_noise:
                        lc_drop = simulate_cadence_dropouts(trunc[None], 0.45, int(rng.randint(1, 10000)))[0]
                        lc_noisy = simulate_photometric_noise(trunc[None], 2.2, int(rng.randint(1, 10000)))[0]
                        ctx_noz = simulate_redshift_degradation(ctx[None], "no_z", fraction=1.0, random_state=int(rng.randint(1, 10000)))[0]
                        lcs.extend([lc_drop, lc_noisy])
                        ctxs.extend([ctx, ctx_noz])
                        labels.extend([cls_name, cls_name])
        return np.array(lcs, dtype=np.float32), np.array(ctxs, dtype=np.float32), np.array(labels)

    def _load_or_build_bundle(self, variant: str) -> _ModelBundle:
        import tensorflow as tf
        from tensorflow import keras

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        model_cache = CACHE_DIR / f"gru_{variant}.keras"
        meta_cache = CACHE_DIR / f"detectors_{variant}.pkl"

        if model_cache.exists() and meta_cache.exists():
            model = keras.models.load_model(model_cache)
            with meta_cache.open("rb") as f:
                meta = pickle.load(f)
            return _ModelBundle(
                name=variant,
                classifier_model=model,
                latent_layer_name=meta["latent_layer_name"],
                mcif=meta["mcif"],
                adaptive=meta["adaptive"],
                val_adapt_scores=meta["val_adapt_scores"],
                val_raw_scores=meta["val_raw_scores"],
            )

        tf.keras.utils.set_random_seed(42 if variant == "clean" else 77)
        model, latent_name, astromcad_classes, _ = build_or_load_streaming_encoder(
            prefer_pretrained=True,
            use_host=True,
        )

        augment = variant == "augmented"
        lc_tr, ctx_tr, y_tr = self._sample_phase_views(COMMON_CLASSES, n_per_class=28, seed=42, augment_noise=augment)
        lc_val, ctx_val, y_val = self._sample_phase_views(COMMON_CLASSES, n_per_class=14, seed=101, augment_noise=augment)

        class_to_head = {c: astromcad_classes.index(c) for c in COMMON_CLASSES}
        y_onehot = np.eye(model.output_shape[-1], dtype=np.float32)[[class_to_head[c] for c in y_tr]]

        epochs = 5 if not augment else 4
        model.fit([lc_tr, ctx_tr], y_onehot, epochs=epochs, batch_size=32, shuffle=True, verbose=0)

        from tensorflow.keras.models import Model

        extractor = Model(inputs=model.inputs, outputs=model.get_layer(latent_name).output)
        z_tr = extractor.predict([lc_tr, ctx_tr], batch_size=128, verbose=0)
        z_val = extractor.predict([lc_val, ctx_val], batch_size=128, verbose=0)

        mcif = MultiClassIsolationForest(n_estimators=150, random_state=42).fit(z_tr, y_tr)
        val_matrix = mcif.score_per_class(z_val)
        adaptive = ClusterStandardizedScorer().fit(val_matrix, y_val, mcif.classes)
        val_raw = np.min(val_matrix, axis=1)
        val_adapt = adaptive.score(val_matrix)

        model.save(model_cache)
        with meta_cache.open("wb") as f:
            pickle.dump(
                {
                    "latent_layer_name": latent_name,
                    "mcif": mcif,
                    "adaptive": adaptive,
                    "val_adapt_scores": val_adapt,
                    "val_raw_scores": val_raw,
                },
                f,
            )

        return _ModelBundle(
            name=variant,
            classifier_model=model,
            latent_layer_name=latent_name,
            mcif=mcif,
            adaptive=adaptive,
            val_adapt_scores=val_adapt,
            val_raw_scores=val_raw,
        )

    def _score_single_trajectory(
        self,
        bundle: _ModelBundle,
        lc: np.ndarray,
        obs_days: np.ndarray,
        ctx: np.ndarray,
        peak_day: float,
        threshold_percentile: float = 95.0,
    ) -> dict:
        """Runs live batched prefix inference from -30 to +70 days for one transient."""
        days_list = list(range(-30, 71))
        unique_snaps: Dict[int, np.ndarray] = {}
        day_to_nobs: Dict[int, int] = {}
        observations: List[dict] = []
        prev_nobs = 0

        for day in days_list:
            trunc, n_obs = truncate_light_curve_at_day(lc, obs_days, day)
            day_to_nobs[day] = n_obs
            if n_obs not in unique_snaps:
                unique_snaps[n_obs] = trunc
            if n_obs > prev_nobs:
                active_idx = np.where((np.abs(trunc[:, 0]) > 1e-8) | (np.abs(trunc[:, 2]) > 1e-8))[0]
                latest_flux = float(trunc[active_idx[-1], 0]) if len(active_idx) else 0.0
                observations.append({"day": int(day), "flux": round(latest_flux, 4), "n_obs": int(n_obs)})
                prev_nobs = n_obs

        nobs_keys = list(unique_snaps.keys())
        lc_batch = np.array([unique_snaps[k] for k in nobs_keys], dtype=np.float32)
        ctx_batch = np.repeat(ctx[None, :], len(nobs_keys), axis=0).astype(np.float32)

        with self._tf_lock:
            z_batch = bundle.extractor.predict([lc_batch, ctx_batch], batch_size=128, verbose=0)
            full_probs = bundle.classifier.predict([lc[None, ...], ctx[None, ...]], verbose=0)[0]

        raw_matrix = bundle.mcif.score_per_class(z_batch)
        raw_scores = np.min(raw_matrix, axis=1)
        adapt_scores = bundle.adaptive.score(raw_matrix)

        # Per-class standardized z-scores so user sees distance relative to each known class
        classes_list = [str(c) for c in bundle.mcif.classes]
        per_class_z_matrix = np.zeros_like(raw_matrix)
        for ci, cname in enumerate(classes_list):
            mu = bundle.adaptive.means.get(cname, 0.0)
            sig = bundle.adaptive.stds.get(cname, 1.0)
            per_class_z_matrix[:, ci] = (raw_matrix[:, ci] - mu) / sig

        threshold_z = float(np.percentile(bundle.val_adapt_scores, threshold_percentile))
        threshold_raw = float(np.percentile(bundle.val_raw_scores, threshold_percentile))

        nobs_to_idx = {k: i for i, k in enumerate(nobs_keys)}
        points = []
        latest_flux_by_obs = {o["n_obs"]: o["flux"] for o in observations}

        for day in days_list:
            n_obs = day_to_nobs[day]
            idx = nobs_to_idx[n_obs]
            adapt_z = float(adapt_scores[idx])
            mcif_raw = float(raw_scores[idx])
            flagged = bool(adapt_z > threshold_z)
            per_class = {
                cname: round(float(per_class_z_matrix[idx, ci]), 3)
                for ci, cname in enumerate(classes_list)
            }
            closest_cls = classes_list[int(np.argmin(raw_matrix[idx]))]
            points.append(
                {
                    "day": int(day),
                    "n_obs": int(n_obs),
                    "flux": float(latest_flux_by_obs.get(n_obs, 0.0)),
                    "mcif_score": round(mcif_raw, 4),
                    "adaptive_z": round(adapt_z, 4),
                    "is_flagged": flagged,
                    "closest_class": closest_cls,
                    "per_class_z": per_class,
                }
            )

        post_zero = [p for p in points if p["day"] >= 0]
        first_flag_day = next((p["day"] for p in post_zero if p["is_flagged"]), None)
        lead_days = round(peak_day - first_flag_day, 1) if first_flag_day is not None else None

        # Top-3 classifier softmax predictions from the GRU head
        top_idx = np.argsort(full_probs)[::-1][:3]
        top_predictions = [
            {"class_name": ASTROMCAD_CLASSES[int(i)], "probability": round(float(full_probs[int(i)]), 4)}
            for i in top_idx
        ]

        return {
            "threshold_z": round(threshold_z, 4),
            "threshold_raw": round(threshold_raw, 4),
            "first_flag_day": first_flag_day,
            "lead_days": lead_days,
            "max_post_z": round(max(p["adaptive_z"] for p in post_zero), 3) if post_zero else 0.0,
            "observations": observations,
            "points": points,
            "top_predictions": top_predictions,
            "classes": classes_list,
        }

    def simulate_what_if(self, params: dict) -> dict:
        """Runs live observational degradations + GRU/MCIF trajectory for a preset event."""
        if not self._ready:
            raise RuntimeError("Live ML engine is still warming up; please retry in a few seconds.")

        event_id = str(params.get("event_id", "Kilonova_2"))
        if event_id not in self.preset_events:
            raise KeyError(f"Unknown event_id: {event_id}")

        ev = self.preset_events[event_id]
        dropout = float(np.clip(float(params.get("cadence_dropout", 0.0)), 0.0, 0.85))
        noise_mult = float(np.clip(float(params.get("noise_multiplier", 1.0)), 1.0, 3.5))
        redshift_mode = str(params.get("redshift_mode", "exact"))
        variant = str(params.get("model_variant", "clean"))
        thresh_pct = float(np.clip(float(params.get("threshold_percentile", 95.0)), 85.0, 99.5))

        bundle = self.bundles.get(variant, self.bundles["clean"])
        lc_deg = ev["lc"].copy()
        ctx_deg = ev["ctx"].copy()
        obs_days = ev["obs_days"].copy()

        if dropout > 0.0:
            lc_deg = simulate_cadence_dropouts(lc_deg[None], dropout_fraction=dropout, random_state=42)[0]
            # Keep obs_days aligned with active masked epochs
            dropped = (np.abs(lc_deg[:, 0]) <= 1e-8) & (np.abs(lc_deg[:, 2]) <= 1e-8)
            obs_days = np.where(dropped, np.inf, obs_days)

        if noise_mult > 1.0:
            lc_deg = simulate_photometric_noise(lc_deg[None], noise_multiplier=noise_mult, random_state=42)[0]

        if redshift_mode in ("photo_z", "no_z"):
            ctx_deg = simulate_redshift_degradation(ctx_deg[None], mode=redshift_mode, scatter_factor=0.05, fraction=1.0, random_state=42)[0]

        result = self._score_single_trajectory(
            bundle=bundle,
            lc=lc_deg,
            obs_days=obs_days,
            ctx=ctx_deg,
            peak_day=ev["peak_day"],
            threshold_percentile=thresh_pct,
        )
        result.update(
            {
                "event_id": event_id,
                "true_class": ev["true_class"],
                "is_anomaly": ev["is_anomaly"],
                "peak_day": ev["peak_day"],
                "model_variant": variant,
                "applied": {
                    "cadence_dropout": dropout,
                    "noise_multiplier": noise_mult,
                    "redshift_mode": redshift_mode,
                    "threshold_percentile": thresh_pct,
                },
            }
        )
        return result

    def score_custom_transient(self, params: dict) -> dict:
        """Scores either a user-configured synthetic light curve or uploaded CSV points."""
        if not self._ready:
            raise RuntimeError("Live ML engine is still warming up; please retry in a few seconds.")

        variant = str(params.get("model_variant", "clean"))
        bundle = self.bundles.get(variant, self.bundles["clean"])
        thresh_pct = float(np.clip(float(params.get("threshold_percentile", 95.0)), 85.0, 99.5))
        redshift = float(np.clip(float(params.get("redshift", 0.08)), 0.0, 2.0))
        ebv = float(np.clip(float(params.get("ebv", 0.04)), 0.0, 0.5))

        csv_rows = params.get("csv_rows")
        lc = np.zeros((656, 4), dtype=np.float32)
        obs_days_pad = np.full(656, np.inf, dtype=np.float32)

        if csv_rows and isinstance(csv_rows, list):
            cleaned = []
            for row in csv_rows[:656]:
                day = float(row.get("day", 0.0))
                flux = float(row.get("flux", 0.0))
                err = max(0.01, float(row.get("err", 0.06)))
                band_raw = str(row.get("band", "g")).strip().lower()
                wl = 0.6233 if band_raw in ("r", "0.6233") else 0.4827
                cleaned.append((day, flux, err, wl))
            cleaned.sort(key=lambda x: x[0])
            n_pts = len(cleaned)
            if n_pts == 0:
                raise ValueError("CSV must contain at least 1 valid observation row.")
            days_arr = np.array([c[0] for c in cleaned], dtype=np.float32)
            flux_arr = np.array([c[1] for c in cleaned], dtype=np.float32)
            err_arr = np.array([c[2] for c in cleaned], dtype=np.float32)
            wl_arr = np.array([c[3] for c in cleaned], dtype=np.float32)
            peak_day = float(days_arr[int(np.argmax(flux_arr))])
            label_title = "Uploaded Custom Light Curve"
        else:
            peak_flux = float(np.clip(float(params.get("peak_flux", 4.2)), 0.3, 12.0))
            peak_day = float(np.clip(float(params.get("peak_day", 5.0)), -10.0, 45.0))
            rise_width = float(np.clip(float(params.get("rise_width", 3.5)), 0.8, 30.0))
            fade_width = float(np.clip(float(params.get("fade_width", 8.0)), 1.0, 50.0))
            cadence_days = float(np.clip(float(params.get("cadence_days", 2.5)), 1.0, 10.0))

            rng = np.random.RandomState(int(abs(peak_flux * 100 + peak_day * 10 + redshift * 1000)) % 100000)
            days_arr = np.arange(-25.0, 68.0, cadence_days, dtype=np.float32)
            days_arr = days_arr[:656]
            sigma = np.where(days_arr < peak_day, rise_width, fade_width)
            signal = peak_flux * np.exp(-((days_arr - peak_day) ** 2) / (2.0 * sigma ** 2))
            flux_arr = (signal + rng.normal(0.0, 0.05, size=len(days_arr))).astype(np.float32)
            err_arr = np.full(len(days_arr), 0.06, dtype=np.float32)
            wl_arr = rng.choice([0.4827, 0.6233], size=len(days_arr)).astype(np.float32)
            label_title = "Custom Parametric Transient"

        seq_len = len(days_arr)
        lc[:seq_len, 0] = flux_arr
        lc[:seq_len, 1] = err_arr
        lc[:seq_len, 2] = normalize_light_curve_time(days_arr, redshift=redshift)
        lc[:seq_len, 3] = wl_arr
        obs_days_pad[:seq_len] = days_arr
        ctx = np.array([ebv, redshift], dtype=np.float32)

        res = self._score_single_trajectory(
            bundle=bundle,
            lc=lc,
            obs_days=obs_days_pad,
            ctx=ctx,
            peak_day=peak_day,
            threshold_percentile=thresh_pct,
        )
        final_pt = res["points"][-1]
        res.update(
            {
                "event_id": "CUSTOM_TRANSIENT",
                "true_class": label_title,
                "peak_day": peak_day,
                "final_adaptive_z": final_pt["adaptive_z"],
                "final_mcif_score": final_pt["mcif_score"],
                "final_flagged": final_pt["is_flagged"],
                "closest_class": final_pt["closest_class"],
            }
        )
        return res

    def generate_triage_batch(self, batch_size: int = 4, variant: str = "clean") -> dict:
        """Simulates a live batch of incoming telescope alerts and scores them via GRU + MCIF."""
        if not self._ready:
            raise RuntimeError("Live ML engine is still warming up; please retry in a few seconds.")

        bundle = self.bundles.get(variant, self.bundles["clean"])
        threshold_z = float(np.percentile(bundle.val_adapt_scores, 95.0))
        rng = np.random.RandomState(4000 + self._triage_counter * 17)

        # Realistic survey mix (~80% common transients, ~20% rare anomalies for demo visibility)
        weights = [0.22, 0.20, 0.16, 0.11, 0.11, 0.06, 0.05, 0.05, 0.04]
        chosen_classes = rng.choice(ALL_SURVEY_CLASSES, size=batch_size, p=weights)

        lcs, ctxs, alerts_meta = [], [], []
        for cls_name in chosen_classes:
            self._triage_counter += 1
            lc, obs_days, ctx, peak_day = _simulate_transient_light_curve(rng, str(cls_name))
            obs_phase = int(rng.randint(2, 36))
            trunc, n_obs = truncate_light_curve_at_day(lc, obs_days, obs_phase)
            lcs.append(trunc)
            ctxs.append(ctx)
            alerts_meta.append(
                {
                    "alert_id": f"ZTF26-{1000 + self._triage_counter}",
                    "true_class": str(cls_name),
                    "is_anomaly": str(cls_name) not in COMMON_CLASSES,
                    "phase_day": obs_phase,
                    "peak_day": round(peak_day, 1),
                    "n_obs": n_obs,
                    "redshift": round(float(ctx[1]), 3),
                }
            )

        lc_batch = np.array(lcs, dtype=np.float32)
        ctx_batch = np.array(ctxs, dtype=np.float32)

        with self._tf_lock:
            z_batch = bundle.extractor.predict([lc_batch, ctx_batch], batch_size=batch_size, verbose=0)
            probs_batch = bundle.classifier.predict([lc_batch, ctx_batch], batch_size=batch_size, verbose=0)

        raw_matrix = bundle.mcif.score_per_class(z_batch)
        adapt_scores = bundle.adaptive.score(raw_matrix)
        classes_list = [str(c) for c in bundle.mcif.classes]

        alerts = []
        for i, meta in enumerate(alerts_meta):
            z_val = float(adapt_scores[i])
            closest = classes_list[int(np.argmin(raw_matrix[i]))]
            gru_top = ASTROMCAD_CLASSES[int(np.argmax(probs_batch[i]))]
            meta.update(
                {
                    "adaptive_z": round(z_val, 3),
                    "mcif_raw": round(float(np.min(raw_matrix[i])), 4),
                    "is_flagged": bool(z_val > threshold_z),
                    "closest_cluster": closest,
                    "gru_guess": gru_top,
                }
            )
            alerts.append(meta)

        return {
            "threshold_z": round(threshold_z, 3),
            "model_variant": variant,
            "alerts": alerts,
        }
