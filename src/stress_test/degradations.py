"""Observational noise, missing cadence, and redshift degradation simulators (Stage 5 / Objective 3).

Provides both:
1. 3D sequential light-curve & 2D context degradations for the Dual-Stream GRU pipeline:
   - simulate_cadence_dropouts
   - simulate_photometric_noise
   - simulate_redshift_degradation
2. 2D tabular feature degradations & sweep helpers for tabular feature benchmarks:
   - cadence_dropout / cadence_dropout_sweep
   - add_photometric_noise / photometric_noise_sweep
   - remove_redshift / redshift_sweep
"""

from typing import Dict, Iterable, Optional, Sequence
import numpy as np

FLUX_FEATURE_SLICE = slice(0, 90)
REDSHIFT_COL = 100


# ---------------------------------------------------------------------------
# Sequential Light-Curve & Context Degradations (3D LC + 2D Context)
# ---------------------------------------------------------------------------


def simulate_cadence_dropouts(
    lc_matrix: np.ndarray,
    dropout_fraction: float = 0.4,
    random_state: int = 42,
) -> np.ndarray:
    """Simulates missed observations due to bad weather or survey cadence interruptions.

    Args:
        lc_matrix: Array of shape (N, N_timesteps, 4) with entries [flux, error, time, wavelength].
        dropout_fraction: Fraction of non-zero observations to drop (0.0 to 0.9).
        random_state: Random seed for reproducibility.

    Returns:
        Degraded light curve array with masked observations.
    """
    if not 0.0 <= dropout_fraction < 1.0:
        raise ValueError(f"dropout_fraction must be in [0, 1), got {dropout_fraction}")
    rng = np.random.RandomState(random_state)
    degraded = lc_matrix.copy()
    n_samples = degraded.shape[0]

    for i in range(n_samples):
        active_indices = np.where(np.abs(degraded[i, :, 0]) > 1e-6)[0]
        if len(active_indices) > 2 and dropout_fraction > 0.0:
            n_drop = min(len(active_indices) - 2, int(len(active_indices) * dropout_fraction))
            if n_drop > 0:
                drop_idx = rng.choice(active_indices, size=n_drop, replace=False)
                degraded[i, drop_idx, :] = 0.0

    return degraded


def simulate_photometric_noise(
    lc_matrix: np.ndarray,
    noise_multiplier: float = 2.0,
    random_state: int = 42,
) -> np.ndarray:
    """Escalates photometric measurement errors and injects proportional Gaussian noise into flux values.

    Args:
        lc_matrix: Array of shape (N, N_timesteps, 4).
        noise_multiplier: Factor by which to escalate uncertainty (e.g., 1.5, 2.0, 3.0).
        random_state: Random seed.

    Returns:
        Noisy light curve array.
    """
    if noise_multiplier < 1.0:
        raise ValueError(f"noise_multiplier must be >= 1.0, got {noise_multiplier}")
    rng = np.random.RandomState(random_state)
    noisy = lc_matrix.copy()

    flux = noisy[:, :, 0]
    error = noisy[:, :, 1]
    active_mask = np.abs(flux) > 1e-6

    noisy[:, :, 1] = error * noise_multiplier
    added_noise = rng.normal(loc=0.0, scale=np.maximum(0.0, error) * (noise_multiplier - 1.0))
    noisy[:, :, 0] = np.where(active_mask, flux + added_noise, 0.0)

    return noisy


def simulate_redshift_degradation(
    context_matrix: np.ndarray,
    mode: str = "photo_z",
    scatter_factor: float = 0.05,
    fraction: float = 1.0,
    random_state: int = 42,
) -> np.ndarray:
    """Simulates real-world alert scenarios where spectroscopic host redshift is unavailable.

    Args:
        context_matrix: Array of shape (N, 2) containing [Milky Way extinction, host redshift].
        mode: 'exact' (no change), 'photo_z' (photometric redshift with scatter), or 'no_z' (zeroed).
        scatter_factor: Photometric redshift error sigma_z / (1 + z).
        fraction: Fraction of samples in [0.0, 1.0] to degrade.
        random_state: Random seed.

    Returns:
        Degraded context array.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    rng = np.random.RandomState(random_state)
    degraded = context_matrix.copy()
    n_samples = degraded.shape[0]
    n_mask = int(n_samples * fraction)

    if mode == "exact" or n_mask == 0:
        return degraded

    mask_idx = rng.choice(n_samples, size=n_mask, replace=False) if n_mask < n_samples else np.arange(n_samples)

    if mode == "no_z":
        degraded[mask_idx, 1] = 0.0
        return degraded
    if mode == "photo_z":
        z_true = degraded[mask_idx, 1]
        sigma = scatter_factor * (1.0 + z_true)
        z_noisy = z_true + rng.normal(0.0, sigma)
        degraded[mask_idx, 1] = np.maximum(0.0, z_noisy)
        return degraded

    raise ValueError(f"Unknown mode: {mode}. Choose from 'exact', 'photo_z', 'no_z'.")


# ---------------------------------------------------------------------------
# Tabular Feature Degradations (2D Feature Matrix)
# ---------------------------------------------------------------------------


def cadence_dropout(
    X: np.ndarray,
    drop_fraction: float,
    random_state: int = 42,
) -> np.ndarray:
    """Simulate missed observations in tabular feature space by zeroing drop_fraction of features per sample."""
    if not 0.0 <= drop_fraction < 1.0:
        raise ValueError(f"drop_fraction must be in [0, 1), got {drop_fraction}")
    rng = np.random.default_rng(random_state)
    X_degraded = X.copy().astype(np.float64)
    if drop_fraction == 0.0:
        return X_degraded
    n_samples, n_features = X_degraded.shape
    n_drop = max(1, int(n_features * drop_fraction))
    for i in range(n_samples):
        drop_cols = rng.choice(n_features, size=n_drop, replace=False)
        X_degraded[i, drop_cols] = 0.0
    return X_degraded


def cadence_dropout_sweep(
    X: np.ndarray,
    drop_levels: Iterable[float] = (0.20, 0.40, 0.60, 0.80),
    random_state: int = 42,
) -> Dict[float, np.ndarray]:
    """Apply cadence_dropout at multiple drop levels."""
    return {level: cadence_dropout(X, level, random_state=random_state) for level in drop_levels}


def add_photometric_noise(
    X: np.ndarray,
    noise_scale: float,
    feature_indices: Optional[Sequence[int]] = None,
    random_state: int = 42,
) -> np.ndarray:
    """Add scaled Gaussian noise to photometric flux/magnitude features."""
    if noise_scale < 1.0:
        raise ValueError(f"noise_scale must be >= 1.0, got {noise_scale}")
    rng = np.random.default_rng(random_state)
    X_noisy = X.copy().astype(np.float64)
    if noise_scale == 1.0:
        return X_noisy

    if feature_indices is None:
        end = min(FLUX_FEATURE_SLICE.stop, X_noisy.shape[1])
        cols = slice(FLUX_FEATURE_SLICE.start, end)
    else:
        cols = np.asarray(feature_indices, dtype=int)

    flux_cols = X_noisy[:, cols]
    feature_stds = np.std(flux_cols, axis=0) + 1e-8
    noise_amplitude = (noise_scale - 1.0) * feature_stds
    noise = rng.normal(loc=0.0, scale=noise_amplitude, size=flux_cols.shape)
    X_noisy[:, cols] = flux_cols + noise
    return X_noisy


def photometric_noise_sweep(
    X: np.ndarray,
    noise_levels: Iterable[float] = (1.5, 2.0, 3.0),
    feature_indices: Optional[Sequence[int]] = None,
    random_state: int = 42,
) -> Dict[float, np.ndarray]:
    """Apply photometric noise at multiple scale levels."""
    return {
        scale: add_photometric_noise(
            X, scale, feature_indices=feature_indices, random_state=random_state
        )
        for scale in noise_levels
    }


def remove_redshift(
    X: np.ndarray,
    fraction: float = 1.0,
    noisy: bool = False,
    noise_std: float = 0.3,
    redshift_col: int = REDSHIFT_COL,
    random_state: int = 42,
) -> np.ndarray:
    """Simulate missing or noisy spectroscopic host redshift in a 2D feature matrix."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    if redshift_col < 0 or redshift_col >= X.shape[1]:
        raise IndexError(f"redshift_col={redshift_col} out of bounds for X with {X.shape[1]} columns")
    rng = np.random.default_rng(random_state)
    X_masked = X.copy().astype(np.float64)
    n_samples = X_masked.shape[0]
    n_mask = int(n_samples * fraction)
    if n_mask == 0:
        return X_masked
    mask_indices = rng.choice(n_samples, size=n_mask, replace=False)
    if noisy:
        z_values = X_masked[mask_indices, redshift_col]
        X_masked[mask_indices, redshift_col] = z_values + rng.normal(
            loc=0.0, scale=noise_std, size=n_mask
        )
    else:
        X_masked[mask_indices, redshift_col] = 0.0
    return X_masked


def redshift_sweep(
    X: np.ndarray,
    fractions: Iterable[float] = (0.25, 0.50, 0.75, 1.00),
    redshift_col: int = REDSHIFT_COL,
    random_state: int = 42,
) -> Dict[float, np.ndarray]:
    """Apply redshift removal at multiple missing fractions."""
    return {
        frac: remove_redshift(
            X, fraction=frac, noisy=False, redshift_col=redshift_col, random_state=random_state
        )
        for frac in fractions
    }
