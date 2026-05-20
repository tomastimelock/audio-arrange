# Filepath: src/audio_arrange/config.py
# Condensed Description: Re-exports RenderConfig under its canonical name for ergonomic top-level import.
# Architecture Layer: Config
# Environment: Local
# Script Hierarchy: RenderConfig
# Dependencies: Internal: models / External: none
# Exposes: RenderConfig
# Configuration: none
from __future__ import annotations

from audio_arrange.models import RenderConfig

__all__ = ["RenderConfig"]
