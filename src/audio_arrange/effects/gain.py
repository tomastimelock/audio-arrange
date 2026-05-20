# Filepath: src/audio_arrange/effects/gain.py
# Condensed Description: Gain ramp and fade envelope generation (equal-power and linear curves).
# Architecture Layer: Effects
# Environment: Local
# Script Hierarchy: fade_in_envelope, fade_out_envelope, apply_gain
# Dependencies: Internal: utils / External: numpy
# Exposes: fade_in_envelope, fade_out_envelope, apply_gain
# Configuration: none
from __future__ import annotations

import logging

import numpy as np

from audio_arrange.utils import db_to_linear

logger = logging.getLogger(__name__)


def fade_in_envelope(n_frames: int, curve: str = "equal_power") -> np.ndarray:
    """Generate a fade-in amplitude envelope.

    Args:
        n_frames: Number of frames in the envelope.
        curve: Envelope shape: "equal_power" (sine-based) or "linear".

    Returns:
        float32 array of shape (n_frames,) rising from 0 to 1.

    Raises:
        ValueError: If curve is not "equal_power" or "linear".
    """
    if n_frames <= 0:
        return np.array([], dtype=np.float32)
    if curve == "equal_power":
        return np.sin(np.linspace(0.0, np.pi / 2.0, n_frames)).astype(np.float32)
    if curve == "linear":
        return np.linspace(0.0, 1.0, n_frames).astype(np.float32)
    raise ValueError(f"Unknown curve type: {curve!r}. Use 'equal_power' or 'linear'.")


def fade_out_envelope(n_frames: int, curve: str = "equal_power") -> np.ndarray:
    """Generate a fade-out amplitude envelope.

    Args:
        n_frames: Number of frames in the envelope.
        curve: Envelope shape: "equal_power" (cosine-based) or "linear".

    Returns:
        float32 array of shape (n_frames,) falling from 1 to 0.

    Raises:
        ValueError: If curve is not "equal_power" or "linear".
    """
    if n_frames <= 0:
        return np.array([], dtype=np.float32)
    if curve == "equal_power":
        return np.cos(np.linspace(0.0, np.pi / 2.0, n_frames)).astype(np.float32)
    if curve == "linear":
        return np.linspace(1.0, 0.0, n_frames).astype(np.float32)
    raise ValueError(f"Unknown curve type: {curve!r}. Use 'equal_power' or 'linear'.")


def apply_gain(audio: np.ndarray, db: float) -> np.ndarray:
    """Apply a static gain in decibels to an audio array.

    Args:
        audio: Input audio array; any shape.
        db: Gain in decibels (positive = louder, negative = quieter).

    Returns:
        float32 array with the same shape as audio, scaled by db.
    """
    return (audio * db_to_linear(db)).astype(np.float32)
