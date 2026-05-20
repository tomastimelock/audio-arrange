# Filepath: src/audio_arrange/utils.py
# Condensed Description: dB-to-linear and linear-to-dB conversions, TPDF dither generation, common array helpers.
# Architecture Layer: Utility
# Environment: Local
# Script Hierarchy: db_to_linear, linear_to_db, tpdf_dither, ensure_2d, ensure_channels
# Dependencies: Internal: none / External: numpy
# Exposes: db_to_linear, linear_to_db, tpdf_dither, ensure_2d, ensure_channels
# Configuration: none
from __future__ import annotations

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)


def db_to_linear(db: float) -> float:
    """Convert a decibel value to a linear amplitude multiplier.

    Args:
        db: Level in decibels.

    Returns:
        Linear amplitude multiplier corresponding to the dB value.
    """
    return 10.0 ** (db / 20.0)


def linear_to_db(linear: float) -> float:
    """Convert a linear amplitude multiplier to decibels.

    Clamps the input to a minimum of 1e-9 to avoid log(0).

    Args:
        linear: Linear amplitude value; values <= 0 are clamped to 1e-9.

    Returns:
        Level in decibels.
    """
    return 20.0 * math.log10(max(linear, 1e-9))


def tpdf_dither(shape: tuple[int, ...], bit_depth: int) -> np.ndarray:
    """Generate TPDF (triangular probability density function) dither noise.

    The noise is scaled to ±1 LSB for the given bit depth, computed as the
    difference of two uniformly distributed random signals.

    Args:
        shape: Output array shape, e.g. (frames, channels).
        bit_depth: Target bit depth (e.g. 16, 24).

    Returns:
        float32 array of TPDF noise scaled to ±1 LSB.
    """
    lsb = 2.0 / (2**bit_depth - 1)
    r1 = np.random.uniform(-0.5, 0.5, shape).astype(np.float32)
    r2 = np.random.uniform(-0.5, 0.5, shape).astype(np.float32)
    return ((r1 - r2) * lsb).astype(np.float32)


def ensure_2d(audio: np.ndarray) -> np.ndarray:
    """Ensure audio is 2-D with shape (frames, channels).

    If the input is 1-D (frames,), it is reshaped to (frames, 1). 2-D inputs
    are returned unchanged.

    Args:
        audio: Input audio array; must be 1-D or 2-D.

    Returns:
        float32 array with shape (frames, channels).

    Raises:
        ValueError: If audio has more than 2 dimensions.
    """
    if audio.ndim == 1:
        return audio.reshape(-1, 1).astype(np.float32)
    if audio.ndim == 2:
        return audio.astype(np.float32)
    raise ValueError(
        f"Audio must be 1-D or 2-D, got shape {audio.shape}. "
        "Reshape to (frames, channels) before passing."
    )


def ensure_channels(audio: np.ndarray, channels: int) -> np.ndarray:
    """Convert audio to the requested number of channels.

    Mono-to-stereo: broadcast the single channel across all output channels.
    Stereo-to-mono: average all input channels into a single channel.
    No-op when channel count already matches.

    Args:
        audio: Input audio, shape (frames, input_channels).
        channels: Target channel count (1 or 2).

    Returns:
        float32 array with shape (frames, channels).

    Raises:
        ValueError: If conversion from the input channel count to the target is
            not supported.
    """
    audio = ensure_2d(audio)
    current = audio.shape[1]
    if current == channels:
        return audio
    if channels == 2 and current == 1:
        logger.debug("Upmixing mono to stereo via broadcast.")
        return np.repeat(audio, 2, axis=1).astype(np.float32)
    if channels == 1 and current == 2:
        logger.debug("Downmixing stereo to mono via channel average.")
        return audio.mean(axis=1, keepdims=True).astype(np.float32)
    raise ValueError(
        f"Cannot convert {current}-channel audio to {channels} channels. "
        "Only mono<->stereo conversions are supported."
    )
