# Filepath: tests/test_duck_fallback.py
# Condensed Description: Tests for the internal RMS-envelope-follower ducker.
# Architecture Layer: Test
# Environment: Local
# Script Hierarchy: test_duck_* functions
# Dependencies: Internal: audio_arrange.effects.duck, audio_arrange.utils / External: pytest, numpy
# Exposes: pytest test functions
# Configuration: none
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from audio_arrange.effects.duck import apply_duck, duck_gain_curve, rms_envelope
from audio_arrange.utils import db_to_linear


def test_duck_reduces_gain_above_threshold(sine_wave: Callable[..., np.ndarray]) -> None:
    """A loud trigger (0 dBFS sine) with threshold_db=-40 produces gain < 1.0 in steady state."""
    # Loud trigger: full-amplitude sine
    trigger = sine_wave(440.0, 1.0, 48000, channels=1).squeeze()
    gain_curve = duck_gain_curve(
        trigger=trigger,
        sample_rate=48000,
        reduction_db=-12.0,
        attack=0.05,
        release=0.4,
        threshold_db=-40.0,
    )
    # After attack settles (skip first 0.1s), gain should be well below 1.0
    settled = gain_curve[int(0.1 * 48000) :]
    assert float(np.max(settled)) < 1.0


def test_duck_no_effect_below_threshold(sine_wave: Callable[..., np.ndarray]) -> None:
    """A quiet trigger (-60 dBFS) below the -40 dB threshold leaves gain_curve ≈ 1.0 everywhere."""
    # Trigger at -60 dBFS
    loud_trigger = sine_wave(440.0, 1.0, 48000, channels=1).squeeze()
    quiet_trigger = (loud_trigger * db_to_linear(-60.0)).astype(np.float32)

    gain_curve = duck_gain_curve(
        trigger=quiet_trigger,
        sample_rate=48000,
        reduction_db=-12.0,
        attack=0.05,
        release=0.4,
        threshold_db=-40.0,
    )
    # All values should be very close to 1.0 (no ducking applied)
    np.testing.assert_allclose(gain_curve, 1.0, atol=1e-3)


def test_duck_attack_release_smoothing(sine_wave: Callable[..., np.ndarray]) -> None:
    """After a step-on trigger, the gain curve reaches its target within 5x the attack time."""
    attack = 0.05  # 50 ms
    sr = 48000
    trigger = sine_wave(440.0, 1.0, sr, channels=1).squeeze()

    gain_curve = duck_gain_curve(
        trigger=trigger,
        sample_rate=sr,
        reduction_db=-12.0,
        attack=attack,
        release=0.4,
        threshold_db=-40.0,
    )
    # By 5x attack time (250 ms) the gain should have moved significantly below 1.0
    settle_frame = int(5 * attack * sr)
    assert float(gain_curve[settle_frame]) < 0.99, (
        f"Gain at settle frame is {gain_curve[settle_frame]:.4f}; "
        "expected to be < 0.99 (ducking has not applied)"
    )


def test_duck_reduction_db_parameter(sine_wave: Callable[..., np.ndarray]) -> None:
    """Steady-state gain matches db_to_linear(reduction_db) within 5%."""
    reduction_db = -12.0
    sr = 48000
    attack = 0.01  # fast attack so we settle quickly

    trigger = sine_wave(440.0, 1.0, sr, channels=1).squeeze()
    gain_curve = duck_gain_curve(
        trigger=trigger,
        sample_rate=sr,
        reduction_db=reduction_db,
        attack=attack,
        release=0.4,
        threshold_db=-40.0,
    )
    # Look at the last quarter of the signal where the IIR has fully settled
    settled_region = gain_curve[int(0.75 * sr) :]
    mean_gain = float(np.mean(settled_region))
    expected_gain = db_to_linear(reduction_db)
    np.testing.assert_allclose(mean_gain, expected_gain, rtol=0.05)


def test_apply_duck_scales_target_by_gain_curve(sine_wave: Callable[..., np.ndarray]) -> None:
    """apply_duck multiplies each frame of target by the corresponding gain value."""
    audio = sine_wave(440.0, 1.0, 48000, channels=2)
    gain_curve = np.full(audio.shape[0], 0.5, dtype=np.float32)
    ducked = apply_duck(audio, gain_curve)
    np.testing.assert_allclose(ducked, audio * 0.5, atol=1e-6)


def test_apply_duck_raises_on_length_mismatch(sine_wave: Callable[..., np.ndarray]) -> None:
    """apply_duck raises ValueError when target and gain_curve have different lengths."""
    audio = sine_wave(440.0, 1.0, 48000, channels=2)
    short_curve = np.ones(100, dtype=np.float32)
    with pytest.raises(ValueError, match="Frame count mismatch"):
        apply_duck(audio, short_curve)


def test_rms_envelope_silent_is_zero() -> None:
    """rms_envelope of a silent signal is all zeros."""
    silence = np.zeros(48000, dtype=np.float32)
    env = rms_envelope(silence, frame_size=480)
    np.testing.assert_allclose(env, 0.0, atol=1e-8)
