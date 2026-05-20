# Filepath: benchmarks/render_5min_6track.py
# Condensed Description: Benchmark render time for a 5-minute 6-track 48kHz stereo project
# Architecture Layer: Benchmark
# Environment: Local
# Script Hierarchy: Standalone
# Dependencies: Internal: audio_arrange / External: numpy
# Exposes: main()
# Configuration: Hardcoded 5-minute duration, 48kHz, 6 tracks, one crossfade, one duck
"""
Benchmark: render a 5-minute, 6-track, 48kHz stereo project.

Synthesises all audio in memory (no disk I/O for source clips) and times
render_to_array(). Target: < 1.5 seconds on a modern laptop.

Run directly:
    python benchmarks/render_5min_6track.py

Exit code is always 0. The script prints PASS or FAIL against the target but does
not gate CI.
"""

import sys
import time

import numpy as np

TARGET_S = 1.5
SR = 48_000
DURATION = 300  # 5 minutes in seconds
CHANNELS = 2


def _sine(freq_hz: float, duration_s: float, amplitude: float = 0.3) -> np.ndarray:
    """Return a float32 stereo sine wave array."""
    frames = int(duration_s * SR)
    t = np.linspace(0, duration_s, frames, endpoint=False, dtype=np.float64)
    mono = (np.sin(2 * np.pi * freq_hz * t) * amplitude).astype(np.float32)
    return np.stack([mono, mono], axis=1)  # (frames, 2)


def _noise(duration_s: float, amplitude: float = 0.15) -> np.ndarray:
    """Return float32 stereo white noise."""
    frames = int(duration_s * SR)
    return (np.random.default_rng(42).standard_normal((frames, CHANNELS)) * amplitude).astype(
        np.float32
    )


def build_timeline():
    """Construct a 6-track Timeline from synthesised audio."""
    # Import here so the module is importable even before the package is installed
    from audio_arrange import Clip, RenderConfig, Timeline

    tl = Timeline(sample_rate=SR, channels=CHANNELS)

    # Track 1: voice narration — band-limited noise centred around speech frequencies
    voice_samples = _noise(DURATION, amplitude=0.25)
    voice = Clip(voice_samples, sample_rate=SR)
    tl.add(voice, track="voice", at=0.0, fade_in=0.1, fade_out=0.5)

    # Track 2: music bed — 110 Hz fundamental (low music tone)
    music_samples = _sine(110.0, DURATION, amplitude=0.2)
    music = Clip(music_samples, sample_rate=SR)
    tl.add(music, track="music", at=0.0, gain_db=-6.0)

    # Tracks 3-6: SFX inserts at four different points in the timeline
    sfx_configs = [
        (220.0, 5.0, 30.0, -3.0),  # freq, duration_s, at_s, gain_db
        (330.0, 3.0, 90.0, -6.0),
        (440.0, 4.0, 150.0, -3.0),
        (550.0, 2.0, 240.0, -9.0),
    ]
    for i, (freq, dur, at, gain) in enumerate(sfx_configs, start=1):
        sfx_samples = _sine(freq, dur, amplitude=0.4)
        sfx_clip = Clip(sfx_samples, sample_rate=SR)
        tl.add(
            sfx_clip,
            track=f"sfx_{i}",
            at=at,
            gain_db=gain,
            fade_in=0.05,
            fade_out=0.1,
        )

    # One crossfade: music intro blends into a slightly different music segment
    # (same clip placed twice for the purpose of the crossfade geometry)
    music2_samples = _sine(138.0, DURATION, amplitude=0.18)
    music2 = Clip(music2_samples, sample_rate=SR)
    tl.add(music2, track="music_b", at=58.0, gain_db=-6.0)
    tl.crossfade(from_track="music", to_track="music_b", at=60.0, duration=4.0)

    # One duck: music bed ducks under voice
    tl.duck(target="music", trigger="voice", reduction_db=-12.0, attack=0.05, release=0.4)

    config = RenderConfig(
        sample_rate=SR,
        channels=CHANNELS,
        headroom_db=-1.0,
        soft_clip=True,
        dither=False,  # skip dither in benchmark; we're timing the mix, not the encode
        progress=False,
    )
    return tl, config


def main() -> int:
    print("audio-arrange benchmark: 5-minute 6-track 48kHz stereo render")
    print(f"  sample_rate = {SR} Hz")
    print(f"  duration    = {DURATION}s ({DURATION // 60}m {DURATION % 60}s)")
    print(f"  channels    = {CHANNELS}")
    print()

    tl, config = build_timeline()

    # Warm up numpy (first call can be slower on some platforms)
    _ = np.zeros((SR, CHANNELS), dtype=np.float32)

    t0 = time.perf_counter()
    samples, sr = tl.render_to_array(config=config)
    t1 = time.perf_counter()

    elapsed = t1 - t0
    passed = elapsed < TARGET_S
    status = "PASS" if passed else "FAIL"

    print(f"render_time_s: {elapsed:.3f}s  (target: < {TARGET_S}s)  {status}")
    print(f"output shape:  {samples.shape}  sr={sr}")

    if not passed:
        print(f"  WARNING: render took {elapsed:.3f}s, which exceeds the {TARGET_S}s target.")
        print("  This is a non-blocking smoke test. CI continues regardless.")

    # Always exit 0 — this is a smoke test, not a gate
    return 0


if __name__ == "__main__":
    sys.exit(main())
