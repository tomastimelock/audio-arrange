# Filepath: src/audio_arrange/effects/__init__.py
# Condensed Description: Convenience re-exports for the effects sub-package.
# Architecture Layer: Effects
# Environment: Local
# Script Hierarchy: apply_gain, apply_pan, apply_crossfade, apply_duck, duck_gain_curve
# Dependencies: Internal: effects/gain, effects/pan, effects/crossfade, effects/duck / External: none
# Exposes: apply_gain, apply_pan, apply_crossfade, apply_duck, duck_gain_curve
# Configuration: none
from __future__ import annotations

from audio_arrange.effects.crossfade import apply_crossfade
from audio_arrange.effects.duck import apply_duck, duck_gain_curve
from audio_arrange.effects.gain import apply_gain
from audio_arrange.effects.pan import apply_pan

__all__ = [
    "apply_crossfade",
    "apply_duck",
    "apply_gain",
    "apply_pan",
    "duck_gain_curve",
]
