"""Numba-compatible reference kernels for automatic gain control."""

from __future__ import annotations

import numpy as np


def _digital_agc_kernel(
    data: np.ndarray,
    initial_gain_db: float,
    alpha_smooth: float,
    alpha_track: float,
    alpha_overflow: float,
    alpha_acquire: float,
    ref_level_db: float,
    track_range_db: float,
    low_level_db: float,
    high_level_db: float,
) -> np.ndarray:
    """Run the sample-by-sample AGC loop in Python or through Numba."""
    output = np.empty_like(data)
    gain_db = initial_gain_db
    level_db = 0.0
    for sample_idx, sample in enumerate(data):
        magnitude = np.abs(sample)
        if not magnitude:
            level_db = -200.0
        elif not sample_idx:
            level_db = np.log(magnitude)
        else:
            level_db = level_db * alpha_smooth + np.log(magnitude) * (1 - alpha_smooth)
        output_db = level_db + gain_db
        diff_db = ref_level_db - output_db

        if level_db <= low_level_db:
            alpha_adjust = 0.0
        elif output_db >= high_level_db:
            alpha_adjust = alpha_overflow
        elif np.abs(diff_db) > track_range_db:
            alpha_adjust = alpha_acquire
        else:
            alpha_adjust = alpha_track

        gain_db += diff_db * alpha_adjust
        output[sample_idx] = sample * np.exp(gain_db)

    return output
