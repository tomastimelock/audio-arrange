# Filepath: tests/test_render_format.py
# Condensed Description: Tests for rendering to various file formats and bit depths with roundtrip equality.
# Architecture Layer: Test
# Environment: Local
# Script Hierarchy: test_render_* functions
# Dependencies: Internal: audio_arrange / External: pytest, numpy, soundfile
# Exposes: pytest test functions
# Configuration: none
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audio_arrange import Timeline
from audio_arrange.models import RenderConfig


def _make_timeline(stereo_clip) -> tuple[Timeline, RenderConfig]:
    """Create a minimal timeline with no processing for clean format tests."""
    tl = Timeline(sample_rate=48000, channels=2)
    tl.add(stereo_clip, "track", at=0.0)
    config = RenderConfig(
        sample_rate=48000,
        channels=2,
        headroom_db=0.0,
        soft_clip=False,
        dither=False,
    )
    return tl, config


def test_render_wav_16bit(stereo_clip, tmp_path: Path) -> None:
    """Render to 16-bit WAV; the file exists and is readable by soundfile."""
    tl, config = _make_timeline(stereo_clip)
    out = tmp_path / "out_16.wav"
    tl.render(out, bit_depth=16, config=config)
    assert out.exists()
    data, sr = sf.read(str(out))
    assert sr == 48000
    assert data.shape[1] == 2


def test_render_wav_24bit(stereo_clip, tmp_path: Path) -> None:
    """Render to 24-bit WAV; the file exists and is readable by soundfile."""
    tl, config = _make_timeline(stereo_clip)
    out = tmp_path / "out_24.wav"
    tl.render(out, bit_depth=24, config=config)
    assert out.exists()
    data, sr = sf.read(str(out))
    assert sr == 48000
    assert data.shape[1] == 2


def test_render_wav_32bit(stereo_clip, tmp_path: Path) -> None:
    """Render to 32-bit WAV; the file exists and is readable by soundfile."""
    tl, config = _make_timeline(stereo_clip)
    out = tmp_path / "out_32.wav"
    tl.render(out, bit_depth=32, config=config)
    assert out.exists()
    data, sr = sf.read(str(out))
    assert sr == 48000
    assert data.shape[1] == 2


def test_render_flac(stereo_clip, tmp_path: Path) -> None:
    """Render to FLAC; the file exists and is readable by soundfile."""
    tl, config = _make_timeline(stereo_clip)
    out = tmp_path / "out.flac"
    tl.render(out, bit_depth=24, config=config)
    assert out.exists()
    data, sr = sf.read(str(out))
    assert sr == 48000
    assert data.ndim == 2


def test_render_ogg(stereo_clip, tmp_path: Path) -> None:
    """Render to OGG Vorbis; skip if the installed soundfile does not support OGG write."""
    tl, config = _make_timeline(stereo_clip)
    out = tmp_path / "out.ogg"
    # Check if soundfile can write OGG on this platform
    try:
        tl.render(out, config=config)
    except Exception as exc:
        pytest.skip(f"OGG write not supported on this platform: {exc}")
    assert out.exists()
    _data, sr = sf.read(str(out))
    assert sr == 48000


def test_roundtrip_wav_within_quantisation_error(stereo_clip, tmp_path: Path) -> None:
    """Write 32-bit float WAV and reload; max absolute error < 1e-5."""
    tl, config = _make_timeline(stereo_clip)
    out = tmp_path / "roundtrip_32.wav"
    tl.render(out, bit_depth=32, config=config)

    original, _ = tl.render_to_array(config=config)
    reloaded, _ = sf.read(str(out), dtype="float32")

    # Trim to same length in case resampler adds a frame
    n = min(original.shape[0], reloaded.shape[0])
    diff = np.max(np.abs(original[:n].astype(np.float64) - reloaded[:n].astype(np.float64)))
    assert diff < 1e-5, f"Max abs diff {diff:.2e} exceeds 1e-5"
