# Filepath: tests/test_manifest.py
# Condensed Description: Tests for TOML manifest parsing and equivalence to programmatic Timeline.
# Architecture Layer: Test
# Environment: Local
# Script Hierarchy: test_manifest_* functions
# Dependencies: Internal: audio_arrange.manifest, audio_arrange / External: pytest, numpy
# Exposes: pytest test functions
# Configuration: none
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from audio_arrange import Clip, Timeline
from audio_arrange.manifest import load_manifest


def test_manifest_minimal(tmp_path: Path, tmp_wav: Callable[..., Path]) -> None:
    """A minimal TOML manifest loads correctly and produces a Timeline with expected tracks."""
    voice_path = tmp_wav(440.0, 1.0, 48000, 2)
    music_path = tmp_wav(220.0, 1.0, 48000, 2)

    # Paths in TOML must be relative to the manifest directory.
    # Both WAVs are already in tmp_path.
    manifest = tmp_path / "ep.toml"
    manifest.write_text(
        f"""
[meta]
sample_rate = 48000
channels = 2

[[event]]
clip = "{voice_path.name}"
track = "voice"
at = 0.0

[[event]]
clip = "{music_path.name}"
track = "music"
at = 0.0
""",
        encoding="utf-8",
    )

    tl = load_manifest(manifest)
    assert "voice" in tl.tracks()
    assert "music" in tl.tracks()
    assert len(tl.events()) == 2


def test_manifest_with_duck(tmp_path: Path, tmp_wav: Callable[..., Path]) -> None:
    """A manifest with a [[duck]] section registers a duck operation on the Timeline."""
    voice_path = tmp_wav(440.0, 1.0, 48000, 2)
    music_path = tmp_wav(220.0, 1.0, 48000, 2)

    manifest = tmp_path / "ep.toml"
    manifest.write_text(
        f"""
[[event]]
clip = "{voice_path.name}"
track = "voice"
at = 0.0

[[event]]
clip = "{music_path.name}"
track = "music"
at = 0.0

[[duck]]
target = "music"
trigger = "voice"
reduction_db = -12.0
""",
        encoding="utf-8",
    )

    tl = load_manifest(manifest)
    # The duck op is stored internally; verify it doesn't raise during render
    assert len(tl.events()) == 2
    # Confirm render completes without error
    mixed, _sr = tl.render_to_array()
    assert mixed.shape[1] == 2


def test_manifest_with_crossfade(tmp_path: Path, tmp_wav: Callable[..., Path]) -> None:
    """A manifest with a [[crossfade]] section registers a crossfade on the Timeline."""
    track_a = tmp_wav(440.0, 2.0, 48000, 2)
    track_b = tmp_wav(220.0, 2.0, 48000, 2)

    manifest = tmp_path / "ep.toml"
    manifest.write_text(
        f"""
[[event]]
clip = "{track_a.name}"
track = "track_a"
at = 0.0

[[event]]
clip = "{track_b.name}"
track = "track_b"
at = 0.0

[[crossfade]]
from_track = "track_a"
to_track = "track_b"
at = 1.0
duration = 0.5
curve = "equal_power"
""",
        encoding="utf-8",
    )

    tl = load_manifest(manifest)
    assert len(tl.events()) == 2
    # Render should succeed with the crossfade registered
    mixed, _sr = tl.render_to_array()
    assert mixed.shape[0] > 0


def test_manifest_equivalent_to_programmatic(tmp_path: Path, tmp_wav: Callable[..., Path]) -> None:
    """A manifest-based Timeline and a programmatic Timeline produce the same duration."""
    voice_path = tmp_wav(440.0, 1.0, 48000, 2)
    music_path = tmp_wav(220.0, 1.0, 48000, 2)

    # Programmatic
    tl_prog = Timeline(sample_rate=48000)
    tl_prog.add(Clip(voice_path), "voice", at=0.0)
    tl_prog.add(Clip(music_path), "music", at=0.0)

    # Manifest-based
    manifest = tmp_path / "ep.toml"
    manifest.write_text(
        f"""
[meta]
sample_rate = 48000
channels = 2

[[event]]
clip = "{voice_path.name}"
track = "voice"
at = 0.0

[[event]]
clip = "{music_path.name}"
track = "music"
at = 0.0
""",
        encoding="utf-8",
    )
    tl_manifest = load_manifest(manifest)

    assert tl_prog.duration == pytest.approx(tl_manifest.duration, abs=1e-3)


def test_manifest_missing_required_key_raises(tmp_path: Path) -> None:
    """A TOML manifest with a missing 'clip' key in [[event]] raises KeyError or ValueError."""
    manifest = tmp_path / "bad.toml"
    manifest.write_text(
        """
[[event]]
track = "voice"
at = 0.0
""",
        encoding="utf-8",
    )

    with pytest.raises((KeyError, ValueError)):
        load_manifest(manifest)
