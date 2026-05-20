# Filepath: tests/test_regression.py
# Condensed Description: Regression tests for three specific historical bugs that must never recur.
# Architecture Layer: Test
# Environment: Local
# Script Hierarchy: test_regression_* functions
# Dependencies: Internal: audio_arrange / External: pytest, numpy
# Exposes: pytest test functions
# Configuration: none
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from audio_arrange import Clip, Timeline
from audio_arrange.io.resample import resample


def test_no_clip_when_summing_three_unity_gain_stereo_clips(
    sine_wave: Callable[..., np.ndarray],
) -> None:
    """Spec §5: Clipping when summing 3 unity-gain stereo clips — auto-headroom prevents hard clip.

    Three full-amplitude stereo clips summed at unity gain would produce +9.5 dBFS
    without protection. The mixer's headroom + soft_clip must keep the output peak ≤ 1.0.
    """
    # Use a sine at amplitude 0.9 so each clip is already near full scale
    audio = (sine_wave(440.0, 1.0, 48000, 2) * 0.9).astype(np.float32)

    tl = Timeline(sample_rate=48000)
    for _ in range(3):
        tl.add(Clip(audio.copy(), sample_rate=48000), "track", at=0.0)

    # Default RenderConfig has soft_clip=True and headroom_db=-1.0
    mixed, _ = tl.render_to_array()

    peak = float(np.max(np.abs(mixed)))
    assert peak <= 1.0, f"Peak amplitude {peak:.4f} exceeds 1.0 — hard clipping occurred."


def test_crossfade_no_frame_boundary_pop(sine_wave: Callable[..., np.ndarray]) -> None:
    """Spec §5: Off-by-one frame boundaries on crossfades — the classic +1/-1 sample pop.

    A crossfade applied entirely within a uniform-value region should produce
    smooth, monotonically-changing values across the crossfade with no sudden jumps.
    The equal-power fade-out starts at 1.0 and ends at 0.0; within the crossfade
    region every consecutive-sample delta must be small (no click).
    """
    from audio_arrange.effects.crossfade import apply_crossfade

    sr = 48000
    crossfade_length = int(0.1 * sr)  # 100 ms crossfade

    # Buffer large enough to hold the crossfade with margin on both sides
    n_frames = crossfade_length * 4
    # Both regions constant 1.0 — the crossfade attenuates from_start region from 1→0
    buffer = np.ones((n_frames, 2), dtype=np.float32)

    from_start = crossfade_length
    to_start = crossfade_length  # same region: simplest test of frame arithmetic

    apply_crossfade(buffer, from_start, to_start, crossfade_length, curve="equal_power")

    # Inside the crossfade window the signal changes smoothly (no sudden jumps).
    # The equal-power fade goes from 1→0 over crossfade_length samples.
    # At 48000 Hz over 4800 samples the maximum per-sample step is ~pi/2 / 4800 ≈ 3e-4.
    # Allow 0.01 to be generous but still catch the +/-1 frame off-by-one pop (delta ≈ 1.0).
    crossfade_region = buffer[from_start : from_start + crossfade_length, 0]
    diff = np.abs(np.diff(crossfade_region))
    max_delta = float(np.max(diff))
    assert max_delta <= 0.01, (
        f"Max consecutive sample delta inside crossfade is {max_delta:.6f}; "
        "expected < 0.01 — a frame-boundary pop is present."
    )


def test_resample_44100_to_48000_no_dc_offset(sine_wave: Callable[..., np.ndarray]) -> None:
    """Spec §5: Resampling between 44.1k and 48k must not introduce DC offset.

    The mean of the resampled output should be < 1e-4 (essentially zero).
    """
    # Generate a 1s sine at 44100 Hz — sine has zero DC by construction
    audio_44k = sine_wave(440.0, 1.0, sample_rate=44100, channels=2)

    # Resample to 48000
    audio_48k = resample(audio_44k, orig_sr=44100, target_sr=48000)

    dc_offset = float(np.abs(np.mean(audio_48k)))
    assert dc_offset < 1e-4, f"DC offset after resampling is {dc_offset:.2e}, expected < 1e-4."
