# Filepath: src/audio_arrange/lufs/normalize.py
# Condensed Description: LUFS integrated-loudness normalization delegating to pyloudnorm, with clear ImportError if absent.
# Architecture Layer: LUFS
# Environment: Local
# Script Hierarchy: normalize_lufs
# Dependencies: Internal: utils / External: numpy, pyloudnorm (optional)
# Exposes: normalize_lufs
# Configuration: none
from __future__ import annotations

import logging

import numpy as np

from audio_arrange.utils import db_to_linear

logger = logging.getLogger(__name__)


def normalize_lufs(
    audio: np.ndarray,
    sample_rate: int,
    target_lufs: float = -16.0,
    true_peak_dbfs: float = -1.0,
) -> np.ndarray:
    """Normalize audio to a target integrated loudness (LUFS).

    Delegates to pyloudnorm for ITU-R BS.1770-4 measurement and gain
    calculation. After loudness normalization a hard true-peak limit is applied
    at true_peak_dbfs to prevent inter-sample peaks from exceeding the ceiling.

    Requires the optional ``[lufs]`` extra:
    ``pip install 'audio-arrange[lufs]'``.

    Args:
        audio: Input audio, shape (frames, channels), float32.
        sample_rate: Sample rate in Hz.
        target_lufs: Target integrated loudness in LUFS (e.g. -16.0).
        true_peak_dbfs: Maximum true-peak ceiling in dBFS (e.g. -1.0).

    Returns:
        Loudness-normalised float32 array with shape (frames, channels).

    Raises:
        ImportError: If pyloudnorm is not installed.
    """
    try:
        import pyloudnorm as pyln  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(
            "LUFS normalization requires audio-arrange[lufs]: pip install 'audio-arrange[lufs]'"
        ) from exc

    audio = audio.astype(np.float64)  # pyloudnorm works in float64
    meter = pyln.Meter(sample_rate)
    measured_lufs = meter.integrated_loudness(audio)

    logger.debug(f"Measured loudness: {measured_lufs:.2f} LUFS, target: {target_lufs:.2f} LUFS.")

    if measured_lufs == float("-inf"):
        logger.debug("Signal is silent; skipping LUFS normalization.")
        return audio.astype(np.float32)

    normalized = pyln.normalize.loudness(audio, measured_lufs, target_lufs)

    # Hard true-peak limit
    peak_ceiling = db_to_linear(true_peak_dbfs)
    normalized = np.clip(normalized, -peak_ceiling, peak_ceiling)

    logger.info(
        f"LUFS normalization: {measured_lufs:.1f} -> {target_lufs:.1f} LUFS, "
        f"true-peak limit {true_peak_dbfs:.1f} dBFS."
    )
    return normalized.astype(np.float32)
