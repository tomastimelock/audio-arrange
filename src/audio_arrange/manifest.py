# Filepath: src/audio_arrange/manifest.py
# Condensed Description: TOML manifest parser that converts a manifest file into a fully-configured Timeline.
# Architecture Layer: Core
# Environment: Local
# Script Hierarchy: load_manifest
# Dependencies: Internal: timeline, clip, models / External: tomllib (stdlib 3.11+) or tomli
# Exposes: load_manifest
# Configuration: none
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from audio_arrange.timeline import Timeline

logger = logging.getLogger(__name__)


def load_manifest(path: str | Path) -> Timeline:
    """Parse a TOML manifest file and return a configured Timeline.

    The manifest may contain the following top-level sections:

    - ``[meta]``: sample_rate, channels
    - ``[[track]]``: name, gain_db
    - ``[[event]]``: clip, track, at, gain_db, fade_in, fade_out, pan
    - ``[[duck]]``: target, trigger, reduction_db, attack, release
    - ``[[crossfade]]``: from_track, to_track, at, duration, curve
    - ``[normalize]``: target_lufs, true_peak_dbfs

    Args:
        path: Path to the TOML manifest file.

    Returns:
        A fully-configured Timeline ready to call .render() on.

    Raises:
        FileNotFoundError: If the manifest file does not exist.
        KeyError: If a required key is missing from a section.
        ImportError: If neither tomllib (Python 3.11+) nor tomli is available.
    """
    try:
        import tomllib  # type: ignore[import]
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "TOML parsing requires Python 3.11+ (tomllib) or tomli: pip install tomli"
            ) from exc

    from audio_arrange.clip import Clip
    from audio_arrange.timeline import Timeline

    path = Path(path).expanduser().resolve()
    logger.info(f"Loading manifest from {path}.")

    with open(path, "rb") as fh:
        data = tomllib.load(fh)

    # [meta] section
    meta = data.get("meta", {})
    sample_rate: int = int(meta.get("sample_rate", 48000))
    channels: int = int(meta.get("channels", 2))

    timeline = Timeline(sample_rate=sample_rate, channels=channels)

    # [[track]] — register static track gains
    for track_data in data.get("track", []):
        name = track_data["name"]
        gain_db = float(track_data.get("gain_db", 0.0))
        timeline.gain(name, gain_db)

    # [[event]] — add clips
    manifest_dir = path.parent
    for event_data in data.get("event", []):
        clip_path_str = event_data["clip"]
        clip_path = manifest_dir / clip_path_str
        clip = Clip(clip_path)
        timeline.add(
            clip=clip,
            track=event_data["track"],
            at=float(event_data.get("at", 0.0)),
            gain_db=float(event_data.get("gain_db", 0.0)),
            fade_in=float(event_data.get("fade_in", 0.0)),
            fade_out=float(event_data.get("fade_out", 0.0)),
            pan=float(event_data.get("pan", 0.0)),
        )

    # [[duck]] — ducking operations
    for duck_data in data.get("duck", []):
        timeline.duck(
            target=duck_data["target"],
            trigger=duck_data["trigger"],
            reduction_db=float(duck_data.get("reduction_db", -12.0)),
            attack=float(duck_data.get("attack", 0.05)),
            release=float(duck_data.get("release", 0.4)),
            threshold_db=float(duck_data.get("threshold_db", -40.0)),
        )

    # [[crossfade]] — crossfade operations
    for cf_data in data.get("crossfade", []):
        timeline.crossfade(
            from_track=cf_data["from_track"],
            to_track=cf_data["to_track"],
            at=float(cf_data["at"]),
            duration=float(cf_data["duration"]),
            curve=cf_data.get("curve", "equal_power"),
        )

    # [normalize] — LUFS normalization
    normalize = data.get("normalize", None)
    if normalize is not None:
        timeline.normalize_lufs(
            target_lufs=float(normalize.get("target_lufs", -16.0)),
            true_peak_dbfs=float(normalize.get("true_peak_dbfs", -1.0)),
        )

    logger.info(
        f"Manifest loaded: {len(timeline.events())} events across {len(timeline.tracks())} tracks."
    )
    return timeline
