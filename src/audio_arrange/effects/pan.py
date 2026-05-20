# Filepath: src/audio_arrange/effects/pan.py
# Condensed Description: Equal-power stereo panning.
# Architecture Layer: Effects
# Environment: Local
# Script Hierarchy: apply_pan
# Dependencies: Internal: utils / External: numpy
# Exposes: apply_pan
# Configuration: none
from __future__ import annotations

import logging

import numpy as np

from audio_arrange.utils import ensure_2d

logger = logging.getLogger(__name__)


def apply_pan(audio: np.ndarray, pan: float) -> np.ndarray:
    """Apply equal-power stereo panning to an audio array.

    For mono input the signal is first upmixed to stereo, then the equal-power
    pan law is applied: left_gain = cos(angle), right_gain = sin(angle), where
    angle maps the [-1, +1] pan range onto [0, pi/2].

    Pan of -1.0 produces a full-left signal (silent right channel).
    Pan of +1.0 produces a full-right signal (silent left channel).
    Pan of 0.0 produces equal power on both channels.

    Args:
        audio: Input audio, shape (frames,) or (frames, channels). Mono is
            upmixed to stereo automatically.
        pan: Pan position in [-1.0, +1.0].

    Returns:
        float32 stereo array, shape (frames, 2).

    Raises:
        ValueError: If pan is outside [-1.0, +1.0].
    """
    if not -1.0 <= pan <= 1.0:
        raise ValueError(
            f"pan must be in [-1.0, 1.0], got {pan}. Use -1.0 for full left, +1.0 for full right."
        )

    audio = ensure_2d(audio)
    if audio.shape[1] == 1:
        # Upmix mono to stereo
        audio = np.repeat(audio, 2, axis=1)

    angle = (pan + 1.0) / 2.0 * (np.pi / 2.0)
    left_gain = float(np.cos(angle))
    right_gain = float(np.sin(angle))

    logger.debug(f"Applying pan={pan:.3f}: left_gain={left_gain:.4f}, right_gain={right_gain:.4f}.")

    result = audio.copy().astype(np.float32)
    result[:, 0] *= left_gain
    result[:, 1] *= right_gain
    return result
