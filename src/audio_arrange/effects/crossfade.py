# Filepath: src/audio_arrange/effects/crossfade.py
# Condensed Description: Equal-power and linear crossfade curve computation across two buffer regions.
# Architecture Layer: Effects
# Environment: Local
# Script Hierarchy: crossfade_envelopes, apply_crossfade
# Dependencies: Internal: effects/gain / External: numpy
# Exposes: crossfade_envelopes, apply_crossfade
# Configuration: none
from __future__ import annotations

import logging

import numpy as np

from audio_arrange.effects.gain import fade_in_envelope, fade_out_envelope

logger = logging.getLogger(__name__)


def crossfade_envelopes(
    n_frames: int,
    curve: str = "equal_power",
) -> tuple[np.ndarray, np.ndarray]:
    """Return a matched fade-out / fade-in envelope pair for a crossfade.

    Args:
        n_frames: Length of the crossfade region in frames.
        curve: Curve shape: "equal_power" or "linear".

    Returns:
        Tuple of (fade_out_env, fade_in_env), each float32 shape (n_frames,).
    """
    fade_out = fade_out_envelope(n_frames, curve)
    fade_in = fade_in_envelope(n_frames, curve)
    return fade_out, fade_in


def apply_crossfade(
    buffer: np.ndarray,
    from_start: int,
    to_start: int,
    n_frames: int,
    curve: str = "equal_power",
) -> None:
    """Apply a crossfade between two regions of a buffer in-place.

    The outgoing region starting at from_start is multiplied by a fade-out
    envelope; the incoming region starting at to_start is multiplied by a
    fade-in envelope. Both regions must already be present in the buffer.

    Args:
        buffer: Audio buffer, shape (total_frames, channels). Mutated in-place.
        from_start: Frame index where the outgoing region begins.
        to_start: Frame index where the incoming region begins.
        n_frames: Length of the crossfade in frames.
        curve: Curve shape: "equal_power" or "linear".

    Raises:
        ValueError: If any region extends beyond the buffer boundaries.
    """
    total_frames = buffer.shape[0]
    from_end = from_start + n_frames
    to_end = to_start + n_frames

    if from_end > total_frames:
        raise ValueError(
            f"Outgoing crossfade region [{from_start}:{from_end}] exceeds "
            f"buffer length {total_frames}."
        )
    if to_end > total_frames:
        raise ValueError(
            f"Incoming crossfade region [{to_start}:{to_end}] exceeds buffer length {total_frames}."
        )

    fade_out, fade_in = crossfade_envelopes(n_frames, curve)

    # Broadcast envelope across channels
    buffer[from_start:from_end] *= fade_out[:, np.newaxis]
    buffer[to_start:to_end] *= fade_in[:, np.newaxis]

    logger.debug(
        f"Applied {curve} crossfade: out=[{from_start}:{from_end}], "
        f"in=[{to_start}:{to_end}], n_frames={n_frames}."
    )
