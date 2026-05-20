# Filepath: src/audio_arrange/lufs/__init__.py
# Condensed Description: Re-exports normalize_lufs for the lufs sub-package.
# Architecture Layer: LUFS
# Environment: Local
# Script Hierarchy: normalize_lufs
# Dependencies: Internal: lufs/normalize / External: none
# Exposes: normalize_lufs
# Configuration: none
from __future__ import annotations

from audio_arrange.lufs.normalize import normalize_lufs

__all__ = ["normalize_lufs"]
