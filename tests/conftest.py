# Filepath: tests/conftest.py
# Condensed Description: Shared pytest fixtures generating synthetic audio without external files.
# Architecture Layer: Test
# Environment: Local
# Script Hierarchy: sr, sine_wave, tmp_wav, stereo_clip
# Dependencies: Internal: audio_arrange / External: pytest, numpy, soundfile
# Exposes: sr, sine_wave, tmp_wav, stereo_clip
# Configuration: none
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def sr() -> int:
    return 48000


@pytest.fixture
def sine_wave() -> Callable[..., np.ndarray]:
    """Factory: sine_wave(freq, duration, sample_rate, channels) -> float32 ndarray (frames, channels)."""

    def _make(
        freq: float = 440.0,
        duration: float = 1.0,
        sample_rate: int = 48000,
        channels: int = 2,
    ) -> np.ndarray:
        t = np.linspace(0, duration, int(duration * sample_rate), endpoint=False)
        wave = np.sin(2 * np.pi * freq * t).astype(np.float32)
        wave = np.stack([wave, wave], axis=1) if channels == 2 else wave[:, np.newaxis]
        return wave

    return _make


@pytest.fixture
def tmp_wav(tmp_path: Path, sine_wave: Callable[..., np.ndarray]) -> Callable[..., Path]:
    """Factory: tmp_wav(freq, duration, sample_rate, channels) -> Path of a WAV file."""

    def _make(
        freq: float = 440.0,
        duration: float = 1.0,
        sample_rate: int = 48000,
        channels: int = 2,
    ) -> Path:
        audio = sine_wave(freq, duration, sample_rate, channels)
        path = tmp_path / f"test_{freq}_{duration}_{sample_rate}_{channels}.wav"
        sf.write(str(path), audio, sample_rate)
        return path

    return _make


@pytest.fixture
def stereo_clip(sine_wave: Callable[..., np.ndarray]):
    """A Clip built directly from a numpy array (no file needed)."""
    from audio_arrange import Clip

    audio = sine_wave(440.0, 1.0, 48000, 2)
    return Clip(audio, sample_rate=48000)
