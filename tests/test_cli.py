# Filepath: tests/test_cli.py
# Condensed Description: CLI smoke tests via subprocess.run and direct main() calls.
# Architecture Layer: Test
# Environment: Local
# Script Hierarchy: test_cli_* functions
# Dependencies: Internal: audio_arrange.cli / External: pytest, subprocess, sys
# Exposes: pytest test functions
# Configuration: none
from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest


def test_cli_help_exits_zero() -> None:
    """audio-arrange --help exits 0 and prints usage information."""
    result = subprocess.run(
        [sys.executable, "-m", "audio_arrange.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "usage:" in result.stdout.lower() or "audio-arrange" in result.stdout.lower()


def test_cli_voice_plus_music(tmp_path: Path, tmp_wav: Callable[..., Path]) -> None:
    """--voice voice.wav --music music.wav --output out.wav produces an output file."""
    voice = tmp_wav(440.0, 1.0, 48000, 2)
    music = tmp_wav(220.0, 1.0, 48000, 2)
    out = tmp_path / "out.wav"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "audio_arrange.cli",
            "--voice",
            str(voice),
            "--music",
            str(music),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"CLI failed: {result.stderr}"
    assert out.exists(), "Output file was not created"


def test_cli_manifest_mode(tmp_path: Path, tmp_wav: Callable[..., Path]) -> None:
    """--manifest ep.toml --output out.wav renders successfully from a TOML manifest."""
    voice_path = tmp_wav(440.0, 1.0, 48000, 2)
    out = tmp_path / "out.wav"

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
""",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "audio_arrange.cli",
            "--manifest",
            str(manifest),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"CLI failed: {result.stderr}"
    assert out.exists(), "Output file was not created"


def test_cli_missing_output_exits_nonzero() -> None:
    """Invoking the CLI without --output exits with a non-zero code."""
    result = subprocess.run(
        [sys.executable, "-m", "audio_arrange.cli", "--voice", "v.wav"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0


def test_cli_voice_only_no_music(tmp_path: Path, tmp_wav: Callable[..., Path]) -> None:
    """--voice only (no music) is a valid quick-mode invocation."""
    voice = tmp_wav(440.0, 1.0, 48000, 2)
    out = tmp_path / "out_voice_only.wav"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "audio_arrange.cli",
            "--voice",
            str(voice),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"CLI failed: {result.stderr}"
    assert out.exists()


def test_cli_main_returns_int() -> None:
    """Calling main(--help) directly returns an integer exit code."""
    from audio_arrange.cli import main

    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0


def test_cli_manifest_and_voice_mutually_exclusive(
    tmp_path: Path, tmp_wav: Callable[..., Path]
) -> None:
    """--manifest and --voice together exit with non-zero (mutually exclusive modes)."""
    voice = tmp_wav(440.0, 1.0, 48000, 2)
    manifest = tmp_path / "ep.toml"
    manifest.write_text("[meta]\nsample_rate = 48000\n", encoding="utf-8")
    out = tmp_path / "out.wav"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "audio_arrange.cli",
            "--manifest",
            str(manifest),
            "--voice",
            str(voice),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
