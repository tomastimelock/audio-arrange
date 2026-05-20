# Filepath: src/audio_arrange/effects/duck.py
# Condensed Description: Internal fallback RMS-envelope-follower ducker used when voice-duck is not installed.
# Architecture Layer: Effects
# Environment: Local
# Script Hierarchy: rms_envelope, duck_gain_curve, apply_duck
# Dependencies: Internal: utils / External: numpy
# Exposes: rms_envelope, duck_gain_curve, apply_duck
# Configuration: none
from __future__ import annotations

import logging
import math

import numpy as np

from audio_arrange.utils import db_to_linear

logger = logging.getLogger(__name__)


def rms_envelope(
    audio: np.ndarray,
    frame_size: int,
) -> np.ndarray:
    """Compute a frame-by-frame RMS envelope of an audio signal.

    Multi-channel audio is mixed down to mono before computing RMS. The output
    has the same length as the input (frames), with each sample holding the RMS
    of the surrounding frame_size window.

    Args:
        audio: Input audio, shape (frames,) or (frames, channels).
        frame_size: Window size in samples.

    Returns:
        float32 array of shape (frames,) containing the per-frame RMS level.
    """
    mono = audio.mean(axis=1).astype(np.float32) if audio.ndim == 2 else audio.astype(np.float32)

    n = len(mono)
    envelope = np.zeros(n, dtype=np.float32)

    # Vectorised block RMS — iterate over non-overlapping frames, then
    # interpolate back to sample resolution.
    n_blocks = n // frame_size
    for i in range(n_blocks):
        start = i * frame_size
        end = start + frame_size
        rms = float(np.sqrt(np.mean(mono[start:end] ** 2)))
        envelope[start:end] = rms

    # Handle the remainder tail
    remainder_start = n_blocks * frame_size
    if remainder_start < n:
        tail = mono[remainder_start:]
        rms = float(np.sqrt(np.mean(tail**2))) if len(tail) > 0 else 0.0
        envelope[remainder_start:] = rms

    return envelope


def duck_gain_curve(
    trigger: np.ndarray,
    sample_rate: int,
    reduction_db: float = -12.0,
    attack: float = 0.05,
    release: float = 0.4,
    threshold_db: float = -40.0,
) -> np.ndarray:
    """Compute a per-sample ducking gain curve driven by a mono trigger signal.

    The curve is 1.0 where the trigger is below the threshold, and ramps
    smoothly toward db_to_linear(reduction_db) where the trigger exceeds it,
    using one-pole IIR smoothing with separate attack and release coefficients.

    Args:
        trigger: Mono trigger audio, shape (frames,) or (frames, 1).
        sample_rate: Sample rate in Hz; used to compute time constants.
        reduction_db: Target gain in dB when trigger is active (e.g. -12.0).
        attack: Attack time in seconds (how fast ducking ramps down).
        release: Release time in seconds (how fast ducking ramps back up).
        threshold_db: RMS level in dB above which ducking is applied.

    Returns:
        float32 gain curve of shape (frames,) with values in
        [db_to_linear(reduction_db), 1.0].
    """
    if trigger.ndim == 2:
        trigger = trigger[:, 0]
    trigger = trigger.astype(np.float32)

    frame_size = max(1, int(sample_rate * 0.010))  # 10 ms
    env_rms = rms_envelope(trigger, frame_size)

    threshold_linear = db_to_linear(threshold_db)
    reduction_linear = db_to_linear(reduction_db)

    # Target gain in dB: reduction_db where active, 0.0 dB where inactive
    target_db = np.where(env_rms > threshold_linear, float(reduction_db), 0.0).astype(np.float32)

    # One-pole IIR smoothing
    attack_coeff = math.exp(-1.0 / (sample_rate * attack))
    release_coeff = math.exp(-1.0 / (sample_rate * release))

    smoothed_db = np.zeros(len(target_db), dtype=np.float32)
    prev = 0.0
    for i in range(len(target_db)):
        t = float(target_db[i])
        # Attack: gain is decreasing (target < prev); release: gain increasing
        coeff = attack_coeff if t < prev else release_coeff
        prev = coeff * prev + (1.0 - coeff) * t
        smoothed_db[i] = prev

    # Convert dB envelope to linear; clamp to valid range
    gain_curve = np.power(10.0, smoothed_db / 20.0).astype(np.float32)
    gain_curve = np.clip(gain_curve, reduction_linear, 1.0).astype(np.float32)

    logger.debug(
        f"duck_gain_curve: min_gain={gain_curve.min():.4f}, "
        f"max_gain={gain_curve.max():.4f}, frames={len(gain_curve)}."
    )
    return gain_curve


def apply_duck(
    target: np.ndarray,
    gain_curve: np.ndarray,
) -> np.ndarray:
    """Apply a per-sample gain curve to a multi-channel target buffer.

    Args:
        target: Audio to duck, shape (frames, channels).
        gain_curve: Linear gain values, shape (frames,).

    Returns:
        float32 array with the same shape as target, with gain applied.

    Raises:
        ValueError: If target and gain_curve have different frame counts.
    """
    if target.shape[0] != gain_curve.shape[0]:
        raise ValueError(
            f"Frame count mismatch: target has {target.shape[0]} frames, "
            f"gain_curve has {gain_curve.shape[0]} frames. "
            "Trim or pad one to match the other before calling apply_duck()."
        )
    return (target * gain_curve[:, np.newaxis]).astype(np.float32)
