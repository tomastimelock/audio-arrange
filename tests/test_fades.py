# Filepath: tests/test_fades.py
# Condensed Description: Tests for fade and crossfade envelope correctness.
# Architecture Layer: Test
# Environment: Local
# Script Hierarchy: test_fade_* functions
# Dependencies: Internal: audio_arrange.effects.gain, audio_arrange.effects.crossfade / External: pytest, numpy
# Exposes: pytest test functions
# Configuration: none
from __future__ import annotations

import numpy as np
import pytest

from audio_arrange.effects.crossfade import crossfade_envelopes
from audio_arrange.effects.gain import fade_in_envelope, fade_out_envelope


def test_fade_in_starts_at_zero() -> None:
    """The first value of a fade-in envelope is 0.0."""
    env = fade_in_envelope(100)
    assert env[0] == pytest.approx(0.0, abs=1e-6)


def test_fade_out_ends_at_zero() -> None:
    """The last value of a fade-out envelope is 0.0."""
    env = fade_out_envelope(100)
    assert env[-1] == pytest.approx(0.0, abs=1e-6)


def test_fade_in_ends_at_one() -> None:
    """The last value of a fade-in envelope is 1.0."""
    env = fade_in_envelope(100)
    assert env[-1] == pytest.approx(1.0, abs=1e-6)


def test_fade_out_starts_at_one() -> None:
    """The first value of a fade-out envelope is 1.0."""
    env = fade_out_envelope(100)
    assert env[0] == pytest.approx(1.0, abs=1e-6)


def test_equal_power_crossfade_midpoint_loudness() -> None:
    """At the midpoint, fade_out² + fade_in² ≈ 1.0 (equal-power property).

    This ensures perceived loudness is constant throughout the crossfade.
    """
    n = 1001  # odd so midpoint is well-defined
    fade_out, fade_in = crossfade_envelopes(n, curve="equal_power")
    mid = n // 2
    power_sum = float(fade_out[mid] ** 2 + fade_in[mid] ** 2)
    np.testing.assert_allclose(power_sum, 1.0, atol=1e-4)


def test_linear_crossfade_midpoint_loudness() -> None:
    """At the midpoint of a linear crossfade, both curves are approximately 0.5."""
    n = 1001
    fade_out, fade_in = crossfade_envelopes(n, curve="linear")
    mid = n // 2
    np.testing.assert_allclose(float(fade_out[mid]), 0.5, atol=1e-3)
    np.testing.assert_allclose(float(fade_in[mid]), 0.5, atol=1e-3)


def test_fade_in_equal_power_shape() -> None:
    """Equal-power fade-in follows a sin curve: first ≈ 0, last ≈ 1."""
    n = 1000
    env = fade_in_envelope(n, curve="equal_power")
    assert float(env[0]) == pytest.approx(0.0, abs=1e-4)
    assert float(env[-1]) == pytest.approx(1.0, abs=1e-4)
    # Midpoint should equal sin(pi/4) = 1/sqrt(2) ≈ 0.7071
    mid = n // 2
    np.testing.assert_allclose(float(env[mid]), np.sin(np.pi / 4), atol=1e-2)


def test_fade_envelopes_return_float32() -> None:
    """Both fade_in_envelope and fade_out_envelope return float32 arrays."""
    assert fade_in_envelope(100).dtype == np.float32
    assert fade_out_envelope(100).dtype == np.float32


def test_fade_envelope_invalid_curve_raises() -> None:
    """Passing an unknown curve name raises ValueError."""
    with pytest.raises(ValueError, match="equal_power"):
        fade_in_envelope(100, curve="unknown")
    with pytest.raises(ValueError, match="equal_power"):
        fade_out_envelope(100, curve="unknown")


def test_fade_envelope_zero_length_returns_empty() -> None:
    """n_frames=0 returns an empty array, not an error."""
    assert len(fade_in_envelope(0)) == 0
    assert len(fade_out_envelope(0)) == 0
