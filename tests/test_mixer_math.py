# Filepath: tests/test_mixer_math.py
# Condensed Description: Tests for numerical correctness of the single-pass mix engine.
# Architecture Layer: Test
# Environment: Local
# Script Hierarchy: test_mixer_math_* functions
# Dependencies: Internal: audio_arrange / External: pytest, numpy
# Exposes: pytest test functions
# Configuration: none
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from audio_arrange import Clip, Timeline
from audio_arrange.models import RenderConfig
from audio_arrange.utils import db_to_linear


def _rms(audio: np.ndarray) -> float:
    """Compute RMS of the entire audio array."""
    return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))


def test_two_clips_at_minus6db_sum_to_0db(sine_wave: Callable[..., np.ndarray]) -> None:
    """Two identical clips each at -6 dB sum to approximately the original 0 dB RMS.

    db_to_linear(-6) + db_to_linear(-6) ≈ 1.0, so summed RMS should match original.
    """
    audio = sine_wave(440.0, 1.0, 48000, 2)
    original_rms = _rms(audio)

    clip_a = Clip(audio.copy(), sample_rate=48000)
    clip_b = Clip(audio.copy(), sample_rate=48000)

    tl = Timeline(sample_rate=48000)
    # Use a config with no soft_clip, no dither, and 0 dB headroom to get clean math
    config = RenderConfig(
        sample_rate=48000,
        channels=2,
        headroom_db=0.0,
        soft_clip=False,
        dither=False,
    )
    tl.add(clip_a, "track", at=0.0, gain_db=-6.0)
    tl.add(clip_b, "track", at=0.0, gain_db=-6.0)
    mixed, _ = tl.render_to_array(config=config)

    # -6 dB + -6 dB in linear ≈ 2 * 0.5012 ≈ 1.0024 of original amplitude
    expected_rms = original_rms * (db_to_linear(-6.0) + db_to_linear(-6.0))
    np.testing.assert_allclose(_rms(mixed), expected_rms, rtol=0.01)


def test_gain_applied_correctly(sine_wave: Callable[..., np.ndarray]) -> None:
    """A clip at -12 dB gain produces RMS equal to db_to_linear(-12) * original RMS."""
    audio = sine_wave(440.0, 1.0, 48000, 2)
    original_rms = _rms(audio)

    clip = Clip(audio, sample_rate=48000)
    tl = Timeline(sample_rate=48000)
    config = RenderConfig(
        sample_rate=48000,
        channels=2,
        headroom_db=0.0,
        soft_clip=False,
        dither=False,
    )
    tl.add(clip, "track", at=0.0, gain_db=-12.0)
    mixed, _ = tl.render_to_array(config=config)

    expected_rms = original_rms * db_to_linear(-12.0)
    np.testing.assert_allclose(_rms(mixed), expected_rms, rtol=0.01)


def test_render_to_array_returns_correct_shape(stereo_clip) -> None:
    """render_to_array returns (frames, 2) float32 for a stereo timeline."""
    tl = Timeline(sample_rate=48000, channels=2)
    tl.add(stereo_clip, "track", at=0.0)
    mixed, sr = tl.render_to_array()

    assert mixed.ndim == 2
    assert mixed.shape[1] == 2
    assert mixed.dtype == np.float32
    assert sr == 48000


def test_zero_pad_when_clips_extend_beyond_each_other(sine_wave: Callable[..., np.ndarray]) -> None:
    """Two clips placed at different times produce an output that covers both."""
    audio = sine_wave(440.0, 1.0, 48000, 2)

    clip_a = Clip(audio.copy(), sample_rate=48000)
    clip_b = Clip(audio.copy(), sample_rate=48000)

    tl = Timeline(sample_rate=48000)
    config = RenderConfig(
        sample_rate=48000,
        channels=2,
        headroom_db=0.0,
        soft_clip=False,
        dither=False,
    )
    tl.add(clip_a, "track", at=0.0)
    tl.add(clip_b, "track", at=2.0)
    mixed, _sr = tl.render_to_array(config=config)

    # clip_b ends at 3.0s => at least 3 * 48000 frames
    assert mixed.shape[0] >= 3 * 48000


def test_render_to_array_dtype_is_float32(sine_wave: Callable[..., np.ndarray]) -> None:
    """Output dtype is always float32 regardless of input."""
    audio = sine_wave(440.0, 1.0, 48000, 2)
    clip = Clip(audio, sample_rate=48000)
    tl = Timeline()
    tl.add(clip, "track", at=0.0)
    mixed, _ = tl.render_to_array()
    assert mixed.dtype == np.float32
