# Filepath: src/audio_arrange/io/resample.py
# Condensed Description: High-quality sample-rate conversion using scipy.signal.resample_poly.
# Architecture Layer: IO
# Environment: Local
# Script Hierarchy: resample
# Dependencies: Internal: none / External: numpy, scipy
# Exposes: resample
# Configuration: none
from __future__ import annotations

import logging
import math

import numpy as np
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio from one sample rate to another.

    Uses scipy.signal.resample_poly for high-quality polyphase resampling.
    Returns the input unchanged when orig_sr == target_sr.  Handles mono
    (1-D or 2-D with 1 channel) and stereo; always returns float32.

    Args:
        audio: Input audio array; 1-D (frames,) or 2-D (frames, channels).
        orig_sr: Source sample rate in Hz.
        target_sr: Target sample rate in Hz.

    Returns:
        float32 array with the same number of channels as the input, resampled
        to target_sr.

    Raises:
        ValueError: If orig_sr or target_sr is not a positive integer.
    """
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(
            f"Sample rates must be positive integers, got orig_sr={orig_sr}, target_sr={target_sr}."
        )
    if orig_sr == target_sr:
        return audio.astype(np.float32)

    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g

    logger.debug(f"Resampling from {orig_sr} Hz to {target_sr} Hz (up={up}, down={down}).")

    is_1d = audio.ndim == 1
    if is_1d:
        audio = audio.reshape(-1, 1)

    channels = audio.shape[1]
    resampled_channels = []
    for ch in range(channels):
        ch_data = audio[:, ch].astype(np.float64)
        ch_resampled = resample_poly(ch_data, up, down)
        resampled_channels.append(ch_resampled.astype(np.float32))

    result = np.stack(resampled_channels, axis=1)

    if is_1d:
        return result[:, 0]
    return result
