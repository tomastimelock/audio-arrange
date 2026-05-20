# Filepath: tests/test_clip.py
# Condensed Description: Tests for Clip construction, lazy loading, trim offsets, and property accessors.
# Architecture Layer: Test
# Environment: Local
# Script Hierarchy: test_clip_* functions
# Dependencies: Internal: audio_arrange.clip / External: pytest, numpy, soundfile
# Exposes: pytest test functions
# Configuration: none
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from audio_arrange.clip import Clip


def test_clip_from_array(sine_wave: Callable[..., np.ndarray]) -> None:
    """Construct Clip from ndarray; .samples returns same data within float32 tolerance."""
    audio = sine_wave(440.0, 1.0, 48000, 2)
    clip = Clip(audio, sample_rate=48000)
    np.testing.assert_allclose(clip.samples, audio, atol=1e-6)


def test_clip_from_file(tmp_wav: Callable[..., Path]) -> None:
    """Load Clip from a WAV path; samples shape should match the file contents."""
    path = tmp_wav(440.0, 1.0, 48000, 2)
    clip = Clip(path)
    # 1 second at 48000 Hz stereo => (48000, 2)
    assert clip.samples.shape == (48000, 2)
    assert clip.samples.dtype == np.float32


def test_clip_start_offset_trims_samples(tmp_wav: Callable[..., Path]) -> None:
    """Clip(path, start_offset=0.5) produces a clip with duration approximately 0.5s."""
    path = tmp_wav(440.0, 1.0, 48000, 2)
    clip = Clip(path, start_offset=0.5)
    # Expected frames: 48000 - 24000 = 24000
    assert clip.samples.shape[0] == pytest.approx(24000, abs=2)
    assert clip.duration == pytest.approx(0.5, abs=1e-3)


def test_clip_end_offset_trims_samples(tmp_wav: Callable[..., Path]) -> None:
    """Clip(path, end_offset=0.5) removes last 0.5s, producing duration approximately 0.5s."""
    path = tmp_wav(440.0, 1.0, 48000, 2)
    clip = Clip(path, end_offset=0.5)
    # Expected frames: 48000 - 24000 = 24000
    assert clip.samples.shape[0] == pytest.approx(24000, abs=2)
    assert clip.duration == pytest.approx(0.5, abs=1e-3)


def test_clip_duration_property(sine_wave: Callable[..., np.ndarray]) -> None:
    """clip.duration == len(clip.samples) / clip.sample_rate."""
    audio = sine_wave(440.0, 1.0, 48000, 2)
    clip = Clip(audio, sample_rate=48000)
    expected = clip.samples.shape[0] / clip.sample_rate
    assert clip.duration == pytest.approx(expected, abs=1e-9)


def test_clip_channels_property(sine_wave: Callable[..., np.ndarray]) -> None:
    """channels == 2 for stereo clip."""
    audio = sine_wave(440.0, 1.0, 48000, 2)
    clip = Clip(audio, sample_rate=48000)
    assert clip.channels == 2


def test_clip_sample_rate_property(sine_wave: Callable[..., np.ndarray]) -> None:
    """sample_rate returns the value passed at construction."""
    audio = sine_wave(440.0, 1.0, 48000, 2)
    clip = Clip(audio, sample_rate=48000)
    assert clip.sample_rate == 48000


def test_clip_requires_sample_rate_for_array(sine_wave: Callable[..., np.ndarray]) -> None:
    """Clip(ndarray) without sample_rate raises ValueError with helpful message."""
    audio = sine_wave(440.0, 1.0, 48000, 2)
    with pytest.raises(ValueError, match="sample_rate"):
        Clip(audio)


def test_clip_rejects_invalid_source() -> None:
    """Clip with a non-path, non-ndarray source raises TypeError."""
    with pytest.raises(TypeError):
        Clip(12345)  # type: ignore[arg-type]
