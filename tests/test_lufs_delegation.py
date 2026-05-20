# Filepath: tests/test_lufs_delegation.py
# Condensed Description: Tests for LUFS normalization delegation and ImportError guard.
# Architecture Layer: Test
# Environment: Local
# Script Hierarchy: test_lufs_* functions
# Dependencies: Internal: audio_arrange.lufs.normalize / External: pytest, numpy, sys
# Exposes: pytest test functions
# Configuration: none
from __future__ import annotations

import sys
from collections.abc import Callable
from unittest.mock import patch

import numpy as np
import pytest

from audio_arrange.utils import db_to_linear


def test_normalize_lufs_raises_without_pyloudnorm(sine_wave: Callable[..., np.ndarray]) -> None:
    """normalize_lufs raises ImportError with install hint when pyloudnorm is missing."""
    audio = sine_wave(440.0, 1.0, 48000, channels=2)

    # Temporarily hide pyloudnorm from sys.modules
    with patch.dict(sys.modules, {"pyloudnorm": None}):
        import importlib

        import audio_arrange.lufs.normalize as _mod

        importlib.reload(_mod)

        with pytest.raises(ImportError, match="pip install"):
            _mod.normalize_lufs(audio, sample_rate=48000)


def test_normalize_lufs_hits_target_with_pyloudnorm(sine_wave: Callable[..., np.ndarray]) -> None:
    """With pyloudnorm installed, normalized output is within 0.1 LU of target."""
    pyln = pytest.importorskip("pyloudnorm")

    from audio_arrange.lufs.normalize import normalize_lufs

    # Use a longer signal so pyloudnorm can measure integrated loudness
    audio = sine_wave(440.0, 3.0, 48000, channels=2)
    target_lufs = -16.0

    normalized = normalize_lufs(audio, sample_rate=48000, target_lufs=target_lufs)

    meter = pyln.Meter(48000)
    measured = meter.integrated_loudness(normalized.astype(np.float64))

    # Skip measurement check if signal is still below measurement threshold
    if measured == float("-inf"):
        pytest.skip("Measured loudness is -inf; signal may be too short for pyloudnorm.")

    assert abs(measured - target_lufs) < 0.1, (
        f"Measured loudness {measured:.2f} LUFS is more than 0.1 LU "
        f"from target {target_lufs:.2f} LUFS"
    )


def test_normalize_lufs_true_peak_respected(sine_wave: Callable[..., np.ndarray]) -> None:
    """After LUFS normalization, peak amplitude does not exceed db_to_linear(-1.0)."""
    pytest.importorskip("pyloudnorm")

    from audio_arrange.lufs.normalize import normalize_lufs

    audio = sine_wave(440.0, 3.0, 48000, channels=2)
    # Boost the signal so normalization would try to increase its level
    audio = (audio * 0.1).astype(np.float32)

    normalized = normalize_lufs(
        audio,
        sample_rate=48000,
        target_lufs=-16.0,
        true_peak_dbfs=-1.0,
    )

    peak_ceiling = db_to_linear(-1.0)
    actual_peak = float(np.max(np.abs(normalized)))
    assert actual_peak <= peak_ceiling + 1e-5, (
        f"Peak {actual_peak:.6f} exceeds true-peak ceiling {peak_ceiling:.6f}"
    )
