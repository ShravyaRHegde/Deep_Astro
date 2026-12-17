"""Real-Time Alert Stream Simulator & Sequential GRU Pipeline (Stage 7).

Simulates real-time telescope alert streams from -30 to +70 days relative to trigger,
extracting 100D latent vectors incrementally as observations arrive and tracking
MCIF + Adaptive anomaly trajectories A(z_s, t) over time.
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from src.models.encoder import build_transient_encoder, extract_latent_space
from src.anomaly.detectors import MultiClassIsolationForest
from src.thresholding.adaptive import ClusterStandardizedScorer

ASTROMCAD_CLASSES = [
    "SNIa",
    "SNIa-91bg",
    "SNIax",
    "SNIb",
    "SNIc",
    "SNIc-BL",
    "SNII",
    "SNIIn",
    "SNIIb",
    "TDE",
    "SLSN-I",
    "AGN",
]


def normalize_light_curve_time(
    days_rel_trigger: np.ndarray,
    redshift: float = 0.0,
) -> np.ndarray:
    """Applies cosmological time-dilation scaling used by astromcad/Deep_Astro:
    t = (days_rel_trigger + 30) / (100 * (1 + z)).
    """
    return (np.asarray(days_rel_trigger, dtype=np.float32) + 30.0) / (100.0 * (1.0 + float(redshift)))


def load_pretrained_astromcad_encoder(use_host: bool = True) -> Tuple[object, str, List[str]]:
    """Loads astromcad's pre-trained GRU classifier weights into a Keras 3 compatible model.

    Keras 3 rejects legacy TF2 HDF5 GRU layer configs containing `time_major=False`.
    Building the exact architecture via `astromcad.build_model` and loading `.h5`
    weights directly bypasses config deserialization while preserving the exact
    124,942 pre-trained parameters.

    Returns:
        (model, latent_layer_name, class_names)
    """
    import astromcad
    from astromcad import build_model

    pkg_dir = os.path.dirname(astromcad.__file__)
    if use_host:
        weights_path = os.path.join(pkg_dir, "Models", "HostClassifier.h5")
        model = build_model(
            latent_size=100,
            ntimesteps=656,
            num_classes=len(ASTROMCAD_CLASSES),
            contextual=2,
            n_features=4,
        )
    else:
        weights_path = os.path.join(pkg_dir, "Models", "NoHostClassifier.h5")
        model = build_model(
            latent_size=100,
            ntimesteps=656,
            num_classes=len(ASTROMCAD_CLASSES),
            contextual=0,
            n_features=4,
        )

    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"astromcad weights not found at {weights_path}")

    model.load_weights(weights_path)
    return model, "latent", list(ASTROMCAD_CLASSES)


def build_or_load_streaming_encoder(
    prefer_pretrained: bool = True,
    use_host: bool = True,
    num_classes: int = 12,
    ntimesteps: int = 656,
) -> Tuple[object, str, List[str], str]:
    """Loads pre-trained astromcad GRU weights if available, otherwise builds fresh encoder."""
    if prefer_pretrained:
        try:
            model, latent_name, classes = load_pretrained_astromcad_encoder(use_host=use_host)
            source = f"astromcad_pretrained ({'HostClassifier.h5' if use_host else 'NoHostClassifier.h5'})"
            return model, latent_name, classes, source
        except Exception as exc:
            print(f"[WARN] Could not load astromcad pre-trained weights ({exc}); using src/models/encoder.py.")

    model = build_transient_encoder(
        latent_dim=100,
        ntimesteps=ntimesteps,
        num_classes=num_classes,
        contextual_features=2 if use_host else 0,
        n_features=4,
    )
    classes = ASTROMCAD_CLASSES[:num_classes]
    return model, "latent_space", classes, "src.models.encoder (newly built)"


def truncate_light_curve_at_day(
    lc: np.ndarray,
    obs_days: np.ndarray,
    current_day: float,
) -> Tuple[np.ndarray, int]:
    """Returns a copy of `lc` keeping only active observations with obs_day <= current_day."""
    truncated = np.zeros_like(lc, dtype=np.float32)
    active_mask = (np.abs(lc[:, 0]) > 1e-8) | (np.abs(lc[:, 2]) > 1e-8)
    visible_mask = active_mask & (obs_days <= current_day)
    n_obs = int(np.sum(visible_mask))
    if n_obs > 0:
        truncated[visible_mask] = lc[visible_mask]
    return truncated, n_obs


def compute_first_detection_day(
    days: Sequence[float],
    scores: Sequence[float],
    threshold: float,
) -> Optional[float]:
    """Returns the first day where score > threshold, or None if never flagged."""
    for d, s in zip(days, scores):
        if s > threshold:
            return float(d)
    return None


class RealTimeAlertStream:
    """Tracks incremental anomaly score trajectories A(z_s, t) across streaming epochs."""

    def __init__(
        self,
        encoder_model: object,
        latent_layer_name: str,
        mcif_detector: MultiClassIsolationForest,
        adaptive_scorer: Optional[ClusterStandardizedScorer] = None,
        use_host_context: bool = True,
        batch_size: int = 256,
    ):
        self.encoder_model = encoder_model
        self.latent_layer_name = latent_layer_name
        self.mcif = mcif_detector
        self.adaptive_scorer = adaptive_scorer
        self.use_host_context = use_host_context
        self.batch_size = batch_size

    def _extract_batched(self, lc_batch: np.ndarray, ctx_batch: Optional[np.ndarray]) -> np.ndarray:
        """Runs a single batched forward pass through the penultimate latent layer."""
        from tensorflow.keras.models import Model

        extractor = Model(
            inputs=self.encoder_model.inputs,
            outputs=self.encoder_model.get_layer(self.latent_layer_name).output,
        )
        inputs = [lc_batch, ctx_batch] if self.use_host_context and ctx_batch is not None else lc_batch
        return extractor.predict(inputs, batch_size=self.batch_size, verbose=0)

    def stream_trajectories(
        self,
        lc_events: np.ndarray,
        obs_days_events: np.ndarray,
        ctx_events: Optional[np.ndarray],
        event_ids: Sequence[str],
        true_classes: Sequence[str],
        is_anomaly: Sequence[bool],
        peak_days: Sequence[float],
        days_grid: Iterable[int] = range(-30, 71),
        threshold_raw: Optional[float] = None,
        threshold_adaptive: Optional[float] = None,
    ) -> pd.DataFrame:
        """Simulates day-by-day alert streaming from -30 to +70 days relative to trigger.

        Deduplicates unchanged observation prefixes across consecutive days so every
        event receives exact daily scores with minimal GRU inference calls.
        """
        days_list = list(days_grid)
        n_events = len(lc_events)

        # 1. Identify unique (event_idx, visible_mask_count) snapshots across all days
        unique_snapshots: Dict[Tuple[int, int], Tuple[np.ndarray, Optional[np.ndarray]]] = {}
        day_to_key: Dict[Tuple[int, int], Tuple[int, int]] = {}
        latest_flux_map: Dict[Tuple[int, int], float] = {}

        for e_idx in range(n_events):
            lc = lc_events[e_idx]
            obs_days = obs_days_events[e_idx]
            ctx = ctx_events[e_idx] if ctx_events is not None else None
            for day in days_list:
                trunc_lc, n_obs = truncate_light_curve_at_day(lc, obs_days, day)
                key = (e_idx, n_obs)
                day_to_key[(e_idx, day)] = key
                if key not in unique_snapshots:
                    unique_snapshots[key] = (trunc_lc, ctx)
                if n_obs > 0:
                    active_idx = np.where((np.abs(trunc_lc[:, 0]) > 1e-8) | (np.abs(trunc_lc[:, 2]) > 1e-8))[0]
                    latest_flux_map[(e_idx, day)] = float(trunc_lc[active_idx[-1], 0])
                else:
                    latest_flux_map[(e_idx, day)] = 0.0

        # 2. Extract 100D latent embeddings for all unique snapshots in one batched call
        keys_ordered = list(unique_snapshots.keys())
        lc_batch = np.array([unique_snapshots[k][0] for k in keys_ordered], dtype=np.float32)
        ctx_batch = (
            np.array([unique_snapshots[k][1] for k in keys_ordered], dtype=np.float32)
            if self.use_host_context and ctx_events is not None
            else None
        )
        z_batch = self._extract_batched(lc_batch, ctx_batch)

        # 3. Score all unique snapshots with MCIF and Adaptive Scorer
        raw_matrix = self.mcif.score_per_class(z_batch)
        raw_scores = np.min(raw_matrix, axis=1)
        adapt_scores = (
            self.adaptive_scorer.score(raw_matrix)
            if self.adaptive_scorer is not None
            else np.full(len(keys_ordered), np.nan)
        )

        key_to_scores = {
            k: (float(raw_scores[i]), float(adapt_scores[i]))
            for i, k in enumerate(keys_ordered)
        }

        # 4. Assemble full 1-day-resolution trajectory DataFrame
        rows = []
        for e_idx in range(n_events):
            for day in days_list:
                key = day_to_key[(e_idx, day)]
                n_obs = key[1]
                mcif_s, adapt_s = key_to_scores[key]

                if threshold_adaptive is not None and not np.isnan(adapt_s):
                    flagged = bool(adapt_s > threshold_adaptive)
                elif threshold_raw is not None:
                    flagged = bool(mcif_s > threshold_raw)
                else:
                    flagged = False

                rows.append(
                    {
                        "event_id": event_ids[e_idx],
                        "true_class": true_classes[e_idx],
                        "is_anomaly": bool(is_anomaly[e_idx]),
                        "day_rel_trigger": int(day),
                        "n_obs_received": int(n_obs),
                        "latest_flux": latest_flux_map[(e_idx, day)],
                        "peak_day": float(peak_days[e_idx]),
                        "mcif_score": round(mcif_s, 6),
                        "adaptive_z_score": round(adapt_s, 6) if not np.isnan(adapt_s) else np.nan,
                        "is_flagged": flagged,
                    }
                )

        return pd.DataFrame(rows)
