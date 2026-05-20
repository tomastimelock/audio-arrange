# Filepath: src/audio_arrange/models.py
# Condensed Description: Pydantic v2 data models shared across the entire package.
# Architecture Layer: Models
# Environment: Local
# Script Hierarchy: Track, Event, RenderConfig
# Dependencies: Internal: none / External: pydantic
# Exposes: Track, Event, RenderConfig
# Configuration: none
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Track(BaseModel):
    """A named track with an optional static gain level.

    Attributes:
        name: Unique track identifier used throughout the timeline.
        gain_db: Static gain applied to all events on this track, in decibels.
    """

    name: str
    gain_db: float = 0.0


class Event(BaseModel):
    """A single audio placement on the timeline.

    Attributes:
        clip: The audio clip to place (type Any to avoid circular import; validated at runtime).
        track: Name of the track this event belongs to.
        at: Start position on the timeline in seconds.
        gain_db: Per-event gain in decibels, added on top of the track gain.
        fade_in: Duration of the fade-in in seconds (equal-power curve).
        fade_out: Duration of the fade-out in seconds (equal-power curve).
        pan: Stereo pan position; -1.0 = full left, 0.0 = centre, +1.0 = full right.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    clip: Any = Field(..., description="Clip instance; validated at runtime.")
    track: str
    at: float
    gain_db: float = 0.0
    fade_in: float = 0.0
    fade_out: float = 0.0
    pan: float = 0.0


class RenderConfig(BaseModel):
    """Configuration for a single render pass.

    Attributes:
        sample_rate: Output sample rate in Hz.
        channels: Number of output channels (1 = mono, 2 = stereo).
        headroom_db: Peak ceiling applied after soft clip; negative value.
        soft_clip: If True, apply tanh soft saturation before peak limiting.
        dither: If True, apply TPDF dither noise before writing to disk.
        progress: If True, show a tqdm progress bar during render.
    """

    sample_rate: int = 48000
    channels: int = 2
    headroom_db: float = -1.0
    soft_clip: bool = True
    dither: bool = True
    progress: bool = False
