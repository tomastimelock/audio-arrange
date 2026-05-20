# Filepath: src/audio_arrange/cli.py
# Condensed Description: argparse CLI — voice+music shorthand flags and manifest-driven mode.
# Architecture Layer: CLI
# Environment: Local
# Script Hierarchy: main
# Dependencies: Internal: timeline, clip, manifest / External: none
# Exposes: main
# Configuration: none
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Run the audio-arrange CLI.

    Two operating modes:
    1. Quick mode: combine --voice and --music files with optional ducking and LUFS normalization.
    2. Manifest mode: render from a TOML manifest file.

    Args:
        argv: Argument list; defaults to sys.argv[1:] when None.

    Returns:
        Exit code: 0 on success, non-zero on failure.
    """
    parser = argparse.ArgumentParser(
        prog="audio-arrange",
        description="Declarative multi-track audio mixing for voice, music, and SFX.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  audio-arrange --voice narration.wav --music bed.wav --duck "
            "--target-lufs -16 --output episode.wav\n"
            "  audio-arrange --manifest episode.toml --output episode.wav"
        ),
    )

    # Quick mode args
    quick_group = parser.add_argument_group("Quick mode")
    quick_group.add_argument(
        "--voice",
        metavar="FILE",
        help="Load a voice audio file and place it at t=0 on track 'voice'.",
    )
    quick_group.add_argument(
        "--music",
        metavar="FILE",
        help="Load a music audio file and place it at t=0 on track 'music'.",
    )
    quick_group.add_argument(
        "--duck",
        action="store_true",
        help="Duck the music track whenever the voice track is active.",
    )
    quick_group.add_argument(
        "--target-lufs",
        metavar="N",
        type=float,
        default=None,
        help="Normalize output to N LUFS (e.g. -16 for podcast, -14 for YouTube).",
    )

    # Manifest mode args
    manifest_group = parser.add_argument_group("Manifest mode")
    manifest_group.add_argument(
        "--manifest",
        metavar="FILE",
        help="Load a TOML manifest file describing the full arrangement.",
    )

    # Shared args
    parser.add_argument(
        "--output",
        "-o",
        metavar="FILE",
        required=True,
        help="Write rendered audio to FILE (format inferred from extension).",
    )
    parser.add_argument(
        "--bit-depth",
        metavar="N",
        type=int,
        default=16,
        choices=[16, 24, 32],
        help="Output bit depth: 16, 24, or 32 (default: 16).",
    )
    parser.add_argument(
        "--sample-rate",
        metavar="HZ",
        type=int,
        default=48000,
        help="Output sample rate in Hz (default: 48000).",
    )

    args = parser.parse_args(argv)

    # Validate mode selection
    using_quick = args.voice is not None or args.music is not None
    using_manifest = args.manifest is not None

    if using_manifest and using_quick:
        parser.error("--manifest cannot be combined with --voice/--music. Use one mode at a time.")
        return 2

    if not using_manifest and not using_quick:
        parser.error(
            "Specify either --manifest FILE or --voice/--music FILE(s). Run with --help for usage."
        )
        return 2

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
        stream=sys.stderr,
    )

    output = Path(args.output)

    if using_manifest:
        return _run_manifest_mode(args, output)
    return _run_quick_mode(args, output)


def _run_quick_mode(args: argparse.Namespace, output: Path) -> int:
    """Execute quick mode: voice + optional music with optional duck and LUFS normalization."""
    from audio_arrange.clip import Clip
    from audio_arrange.models import RenderConfig
    from audio_arrange.timeline import Timeline

    config = RenderConfig(sample_rate=args.sample_rate)
    timeline = Timeline(sample_rate=args.sample_rate)

    if args.voice:
        voice_path = Path(args.voice)
        if not voice_path.exists():
            sys.stderr.write(f"error: voice file not found: {voice_path}\n")
            return 1
        voice_clip = Clip(voice_path)
        timeline.add(voice_clip, track="voice", at=0.0)

    if args.music:
        music_path = Path(args.music)
        if not music_path.exists():
            sys.stderr.write(f"error: music file not found: {music_path}\n")
            return 1
        music_clip = Clip(music_path)
        timeline.add(music_clip, track="music", at=0.0)

    if args.duck:
        if not args.voice or not args.music:
            sys.stderr.write("error: --duck requires both --voice and --music to be specified.\n")
            return 1
        timeline.duck("music", "voice")

    if args.target_lufs is not None:
        timeline.normalize_lufs(target_lufs=args.target_lufs)

    try:
        rendered = timeline.render(output, bit_depth=args.bit_depth, config=config)
        sys.stderr.write(f"Written: {rendered}\n")
        return 0
    except Exception as exc:
        sys.stderr.write(f"error: render failed: {exc}\n")
        return 1


def _run_manifest_mode(args: argparse.Namespace, output: Path) -> int:
    """Execute manifest mode: load TOML manifest and render."""
    from audio_arrange.manifest import load_manifest
    from audio_arrange.models import RenderConfig

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        sys.stderr.write(f"error: manifest file not found: {manifest_path}\n")
        return 1

    try:
        timeline = load_manifest(manifest_path)
    except Exception as exc:
        sys.stderr.write(f"error: failed to load manifest: {exc}\n")
        return 1

    config = RenderConfig(sample_rate=args.sample_rate)
    try:
        rendered = timeline.render(output, bit_depth=args.bit_depth, config=config)
        sys.stderr.write(f"Written: {rendered}\n")
        return 0
    except Exception as exc:
        sys.stderr.write(f"error: render failed: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
