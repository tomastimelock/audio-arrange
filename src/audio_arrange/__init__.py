# Filepath: src/audio_arrange/__init__.py
# Condensed Description: Package version declaration and public API re-exports.
# Architecture Layer: Core
# Environment: Local
# Script Hierarchy: Timeline, Clip, RenderConfig, Track, Event
# Dependencies: Internal: timeline, clip, config, models / External: none
# Exposes: Timeline, Clip, RenderConfig, Track, Event
# Configuration: none
from __future__ import annotations

__version__ = "0.1.0"

from audio_arrange.clip import Clip
from audio_arrange.config import RenderConfig
from audio_arrange.models import Event, Track
from audio_arrange.timeline import Timeline

__all__ = ["Clip", "Event", "RenderConfig", "Timeline", "Track"]
