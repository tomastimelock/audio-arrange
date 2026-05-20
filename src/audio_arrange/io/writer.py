# Filepath: src/audio_arrange/io/writer.py
# Condensed Description: soundfile-backed encoder with bit-depth selection and optional TPDF dither.
# Architecture Layer: IO
# Environment: Local
# Script Hierarchy: write
# Dependencies: Internal: utils / External: soundfile, numpy
# Exposes: write
# Configuration: none
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from audio_arrange.utils import tpdf_dither

logger = logging.getLogger(__name__)

_PCM_SUBTYPE: dict[int, str] = {
    16: "PCM_16",
    24: "PCM_24",
    32: "PCM_32",
}

_FLOAT_FORMATS = {"ogg", "vorbis"}


def write(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int,
    format: str | None = None,
    bit_depth: int = 16,
    dither: bool = True,
) -> Path:
    """Write audio to disk using soundfile.

    The output format is inferred from the file extension when format is None.
    TPDF dither is applied before writing when dither=True and bit_depth < 32.

    Args:
        path: Destination file path.
        audio: Audio data, shape (frames, channels) or (frames,), float32.
        sample_rate: Sample rate in Hz.
        format: Explicit soundfile format string (e.g. "WAV", "FLAC"). Inferred
            from extension if None.
        bit_depth: Target bit depth: 16, 24, or 32.
        dither: Apply TPDF dither noise before writing.

    Returns:
        Resolved Path of the written file.

    Raises:
        ValueError: If bit_depth is not 16, 24, or 32.
    """
    if bit_depth not in _PCM_SUBTYPE and bit_depth != 32:
        raise ValueError(f"Unsupported bit_depth={bit_depth}. Choose 16, 24, or 32.")

    path = Path(path).expanduser().resolve()
    ext = path.suffix.lower().lstrip(".")

    inferred_format = format if format is not None else ext.upper()

    # Determine subtype
    if ext in _FLOAT_FORMATS or inferred_format.upper() in {"OGG", "VORBIS"}:
        subtype = "FLOAT"
    else:
        subtype = _PCM_SUBTYPE.get(bit_depth, "FLOAT")

    audio_out = audio.astype(np.float32)

    if dither and bit_depth < 32:
        noise = tpdf_dither(audio_out.shape, bit_depth)
        audio_out = np.clip(audio_out + noise, -1.0, 1.0).astype(np.float32)

    sf.write(str(path), audio_out, sample_rate, subtype=subtype, format=inferred_format)
    logger.info(
        f"Wrote {path.name}: {audio_out.shape[0]} frames, {sample_rate} Hz, {bit_depth}-bit."
    )
    return path
