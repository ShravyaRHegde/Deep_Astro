"""Observational stress-testing package for Deep_Astro (Objective 3)."""

from .degradations import (
    simulate_cadence_dropouts,
    simulate_photometric_noise,
    simulate_redshift_degradation,
    cadence_dropout,
    cadence_dropout_sweep,
    add_photometric_noise,
    photometric_noise_sweep,
    remove_redshift,
    redshift_sweep,
)

__all__ = [
    "simulate_cadence_dropouts",
    "simulate_photometric_noise",
    "simulate_redshift_degradation",
    "cadence_dropout",
    "cadence_dropout_sweep",
    "add_photometric_noise",
    "photometric_noise_sweep",
    "remove_redshift",
    "redshift_sweep",
]
