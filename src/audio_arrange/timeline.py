# Filepath: src/audio_arrange/timeline.py
# Condensed Description: Timeline orchestrator — declarative API, holds events/crossfades/duck ops, calls mixer on render.
# Architecture Layer: Core
# Environment: Local
# Script Hierarchy: Timeline.__init__, Timeline.add, Timeline.crossfade, Timeline.gain, Timeline.duck, Timeline.normalize_lufs, Timeline.render, Timeline.render_to_array, Timeline.duration, Timeline.tracks, Timeline.events
# Dependencies: Internal: clip, models, mixer, io/writer, lufs/normalize, effects/duck, utils / External: numpy
# Exposes: Timeline
# Configuration: RenderConfig
from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import numpy as np

from audio_arrange.models import Event, RenderConfig

logger = logging.getLogger(__name__)


class Timeline:
    """A multi-track timeline for declarative audio mixing.

    All operations are declarative — nothing is rendered until .render() or
    .render_to_array() is called. Events, gains, duck operations, and crossfades
    are stored and applied in a single pass during render.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        channels: int = 2,
    ) -> None:
        """Initialise an empty Timeline.

        Args:
            sample_rate: Default output sample rate in Hz.
            channels: Default output channel count (1 = mono, 2 = stereo).
        """
        self._sample_rate = sample_rate
        self._channels = channels
        self._events: list[Event] = []
        self._track_gains: dict[str, float] = {}
        self._crossfade_ops: list[dict] = []
        self._duck_ops: list[dict] = []
        self._lufs_params: dict | None = None
        # Track insertion order
        self._track_order: list[str] = []

    def add(
        self,
        clip: object,
        track: str,
        at: float,
        gain_db: float = 0.0,
        fade_in: float = 0.0,
        fade_out: float = 0.0,
        pan: float = 0.0,
    ) -> Event:
        """Add an audio clip to the timeline.

        Args:
            clip: Clip instance to place on the timeline.
            track: Track name; created lazily if it does not exist.
            at: Start position in seconds.
            gain_db: Per-event gain in dB.
            fade_in: Fade-in duration in seconds.
            fade_out: Fade-out duration in seconds.
            pan: Pan position; -1.0 = full left, +1.0 = full right.

        Returns:
            The created Event instance for later reference.
        """
        event = Event(
            clip=clip,
            track=track,
            at=at,
            gain_db=gain_db,
            fade_in=fade_in,
            fade_out=fade_out,
            pan=pan,
        )
        self._events.append(event)
        if track not in self._track_order:
            self._track_order.append(track)
        logger.debug(f"Added event: track={track!r}, at={at}s, gain={gain_db}dB.")
        return event

    def crossfade(
        self,
        from_track: str,
        to_track: str,
        at: float,
        duration: float,
        curve: Literal["equal_power", "linear"] = "equal_power",
    ) -> None:
        """Register a crossfade between two tracks.

        The crossfade midpoint is at seconds; duration is the total length.
        The outgoing (from_track) fade-out starts at at - duration/2;
        the incoming (to_track) fade-in starts at at - duration/2 as well
        (the two regions overlap symmetrically around at).

        Args:
            from_track: Track that fades out.
            to_track: Track that fades in.
            at: Crossfade midpoint in seconds.
            duration: Total crossfade length in seconds.
            curve: Curve shape: "equal_power" or "linear".
        """
        self._crossfade_ops.append(
            {
                "from_track": from_track,
                "to_track": to_track,
                "at": at,
                "duration": duration,
                "curve": curve,
            }
        )
        logger.debug(
            f"Registered crossfade: {from_track!r} -> {to_track!r} at {at}s, "
            f"duration={duration}s, curve={curve!r}."
        )

    def gain(self, track: str, db: float) -> None:
        """Set a static gain for a track.

        This gain is applied to all events on the given track during render.

        Args:
            track: Track name.
            db: Gain in decibels.
        """
        self._track_gains[track] = db
        if track not in self._track_order:
            self._track_order.append(track)
        logger.debug(f"Set track gain: {track!r} = {db} dB.")

    def duck(
        self,
        target: str,
        trigger: str,
        reduction_db: float = -12.0,
        attack: float = 0.05,
        release: float = 0.4,
        threshold_db: float = -40.0,
    ) -> None:
        """Register a ducking operation.

        When the trigger track exceeds threshold_db the target track is
        attenuated by reduction_db. Tries voice_duck if installed, otherwise
        uses the internal RMS envelope follower.

        Args:
            target: Track to attenuate.
            trigger: Track that drives the ducking.
            reduction_db: Attenuation in dB when trigger is active.
            attack: Attack time in seconds.
            release: Release time in seconds.
            threshold_db: RMS threshold in dBFS above which ducking activates.
        """
        self._duck_ops.append(
            {
                "target": target,
                "trigger": trigger,
                "reduction_db": reduction_db,
                "attack": attack,
                "release": release,
                "threshold_db": threshold_db,
            }
        )
        logger.debug(
            f"Registered duck: target={target!r}, trigger={trigger!r}, reduction={reduction_db}dB."
        )

    def normalize_lufs(
        self,
        target_lufs: float = -16.0,
        true_peak_dbfs: float = -1.0,
    ) -> None:
        """Schedule LUFS normalization to be applied after mixing.

        Args:
            target_lufs: Target integrated loudness (e.g. -16.0 for podcast).
            true_peak_dbfs: True-peak ceiling in dBFS.
        """
        self._lufs_params = {
            "target_lufs": target_lufs,
            "true_peak_dbfs": true_peak_dbfs,
        }
        logger.debug(f"Scheduled LUFS normalization: {target_lufs} LUFS.")

    def render(
        self,
        output: str | Path,
        format: str | None = None,
        bit_depth: int = 16,
        config: RenderConfig | None = None,
    ) -> Path:
        """Render the timeline to an audio file.

        Args:
            output: Destination file path.
            format: Explicit format string (e.g. "WAV"). Inferred from extension
                if None.
            bit_depth: Output bit depth: 16, 24, or 32.
            config: RenderConfig; defaults to RenderConfig() if None.

        Returns:
            Resolved Path of the written file.
        """
        from audio_arrange.io.writer import write

        mixed, sr = self.render_to_array(config=config)
        out_path = write(output, mixed, sr, format=format, bit_depth=bit_depth)
        logger.info(f"Rendered to {out_path}.")
        return out_path

    def render_to_array(
        self,
        config: RenderConfig | None = None,
    ) -> tuple[np.ndarray, int]:
        """Render the timeline to a numpy array.

        Args:
            config: RenderConfig; defaults to RenderConfig() if None.

        Returns:
            Tuple of (audio_float32, sample_rate).
        """
        from audio_arrange.mixer import mix

        if config is None:
            config = RenderConfig(
                sample_rate=self._sample_rate,
                channels=self._channels,
            )

        # Resolve crossfade ops to frame indices
        resolved_crossfades = self._resolve_crossfade_ops(config)

        # Resolve duck ops to frame ranges
        resolved_ducks = self._resolve_duck_ops(config)

        mixed = mix(
            events=self._events,
            track_gains=self._track_gains,
            crossfade_ops=resolved_crossfades,
            duck_ops=resolved_ducks,
            config=config,
        )

        if self._lufs_params is not None:
            from audio_arrange.lufs.normalize import normalize_lufs

            mixed = normalize_lufs(
                mixed,
                config.sample_rate,
                target_lufs=self._lufs_params["target_lufs"],
                true_peak_dbfs=self._lufs_params["true_peak_dbfs"],
            )

        return mixed, config.sample_rate

    def _resolve_crossfade_ops(self, config: RenderConfig) -> list[dict]:
        """Convert declarative crossfade dicts to frame-index dicts for the mixer."""
        resolved = []
        for op in self._crossfade_ops:
            sr = config.sample_rate
            at_frame = int(op["at"] * sr)
            half = int(op["duration"] / 2.0 * sr)
            n_frames = int(op["duration"] * sr)
            from_start = max(0, at_frame - half)
            to_start = max(0, at_frame - half)
            resolved.append(
                {
                    "from_start": from_start,
                    "to_start": to_start,
                    "n_frames": n_frames,
                    "curve": op.get("curve", "equal_power"),
                    "from_track": op["from_track"],
                    "to_track": op["to_track"],
                }
            )
        return resolved

    def _resolve_duck_ops(self, config: RenderConfig) -> list[dict]:
        """Convert declarative duck dicts to frame-range dicts for the mixer."""
        resolved = []
        sr = config.sample_rate

        # Compute the full timeline length from events
        total_frames = 0
        for event in self._events:
            clip_frames = event.clip.samples.shape[0]
            if event.clip.sample_rate != sr:
                ratio = sr / event.clip.sample_rate
                clip_frames = int(clip_frames * ratio) + 1
            end = int(event.at * sr) + clip_frames
            total_frames = max(total_frames, end)

        if total_frames == 0:
            return []

        for op in self._duck_ops:
            target_track = op["target"]
            trigger_track = op["trigger"]

            # Find frame extents for target and trigger tracks
            target_start, target_end = self._track_frame_extent(target_track, sr, total_frames)
            trigger_start, trigger_end = self._track_frame_extent(trigger_track, sr, total_frames)

            resolved.append(
                {
                    "target_start": target_start,
                    "target_end": target_end,
                    "trigger_start": trigger_start,
                    "trigger_end": trigger_end,
                    "reduction_db": op.get("reduction_db", -12.0),
                    "attack": op.get("attack", 0.05),
                    "release": op.get("release", 0.4),
                    "threshold_db": op.get("threshold_db", -40.0),
                }
            )
        return resolved

    def _track_frame_extent(self, track: str, sr: int, total_frames: int) -> tuple[int, int]:
        """Return (start_frame, end_frame) for all events on a given track."""
        track_events = [e for e in self._events if e.track == track]
        if not track_events:
            return 0, total_frames

        start = total_frames
        end = 0
        for event in track_events:
            clip_frames = event.clip.samples.shape[0]
            if event.clip.sample_rate != sr:
                ratio = sr / event.clip.sample_rate
                clip_frames = int(clip_frames * ratio) + 1
            ev_start = int(event.at * sr)
            ev_end = ev_start + clip_frames
            start = min(start, ev_start)
            end = max(end, ev_end)

        return max(0, start), min(end, total_frames)

    @property
    def duration(self) -> float:
        """Total duration of the timeline in seconds, computed from the latest event end."""
        if not self._events:
            return 0.0
        return max(event.at + event.clip.duration for event in self._events)

    def tracks(self) -> list[str]:
        """Return unique track names in insertion order."""
        # Include tracks that only have gains set (no events)
        event_tracks = list(dict.fromkeys(e.track for e in self._events))
        # Merge with track_order preserving insertion order
        seen: dict[str, None] = {}
        for t in self._track_order:
            seen[t] = None
        for t in event_tracks:
            seen[t] = None
        return list(seen)

    def events(self, track: str | None = None) -> list[Event]:
        """Return events, optionally filtered to a single track.

        Args:
            track: If given, return only events on this track.

        Returns:
            List of Event instances in the order they were added.
        """
        if track is None:
            return list(self._events)
        return [e for e in self._events if e.track == track]
