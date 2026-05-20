# Filepath: tests/test_pan.py
# Condensed Description: Tests for equal-power stereo panning channel isolation and power preservation.
# Architecture Layer: Test
# Environment: Local
# Script Hierarchy: test_pan_* functions
# Dependencies: Internal: audio_arrange.effects.pan / External: pytest, numpy
# Exposes: pytest test functions
# Configuration: none
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from audio_arrange.effects.pan import apply_pan


def test_pan_minus1_silences_right_channel(sine_wave: Callable[..., np.ndarray]) -> None:
    """pan=-1.0 routes all signal to the left channel; right channel is silent."""
    # Use mono input so we explicitly test the upmix + pan path
    audio = sine_wave(440.0, 1.0, 48000, channels=1)
    panned = apply_pan(audio, pan=-1.0)
    assert panned.shape == (48000, 2)
    np.testing.assert_allclose(panned[:, 1], 0.0, atol=1e-6)


def test_pan_plus1_silences_left_channel(sine_wave: Callable[..., np.ndarray]) -> None:
    """pan=+1.0 routes all signal to the right channel; left channel is silent."""
    audio = sine_wave(440.0, 1.0, 48000, channels=1)
    panned = apply_pan(audio, pan=1.0)
    assert panned.shape == (48000, 2)
    np.testing.assert_allclose(panned[:, 0], 0.0, atol=1e-6)


def test_pan_zero_equal_channels(sine_wave: Callable[..., np.ndarray]) -> None:
    """pan=0.0 produces equal power on both channels."""
    audio = sine_wave(440.0, 1.0, 48000, channels=1)
    panned = apply_pan(audio, pan=0.0)
    rms_left = float(np.sqrt(np.mean(panned[:, 0] ** 2)))
    rms_right = float(np.sqrt(np.mean(panned[:, 1] ** 2)))
    np.testing.assert_allclose(rms_left, rms_right, rtol=1e-4)


def test_pan_preserves_total_power(sine_wave: Callable[..., np.ndarray]) -> None:
    """Equal-power panning: sum-of-squares is the same before and after panning.

    For a mono signal panned to any position, the total power (L² + R²) equals
    the original power because cos²(θ) + sin²(θ) = 1.
    """
    audio = sine_wave(440.0, 1.0, 48000, channels=1)
    # Original power: signal duplicated to both channels in apply_pan's upmix,
    # then each channel multiplied by cos/sin. Total = original * (cos² + sin²) = original.
    original_power = float(np.sum(audio.astype(np.float64) ** 2))

    for pan_val in [-1.0, -0.5, 0.0, 0.5, 1.0]:
        panned = apply_pan(audio, pan=pan_val)
        total_power = float(np.sum(panned.astype(np.float64) ** 2))
        np.testing.assert_allclose(
            total_power, original_power, rtol=1e-4, err_msg=f"Power not preserved at pan={pan_val}"
        )


def test_pan_out_of_range_raises() -> None:
    """apply_pan raises ValueError when pan is outside [-1.0, +1.0]."""
    audio = np.zeros((100, 2), dtype=np.float32)
    with pytest.raises(ValueError, match=r"\[-1\.0, 1\.0\]"):
        apply_pan(audio, pan=1.5)
    with pytest.raises(ValueError, match=r"\[-1\.0, 1\.0\]"):
        apply_pan(audio, pan=-2.0)


def test_pan_stereo_input_accepted(sine_wave: Callable[..., np.ndarray]) -> None:
    """apply_pan accepts stereo (frames, 2) input without error."""
    audio = sine_wave(440.0, 1.0, 48000, channels=2)
    panned = apply_pan(audio, pan=0.5)
    assert panned.shape == (48000, 2)
    assert panned.dtype == np.float32
