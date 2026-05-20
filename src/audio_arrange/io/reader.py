# Filepath: src/audio_arrange/io/reader.py
# Condensed Description: soundfile-backed audio loader with optional MP3 decode via pedalboard.
# Architecture Layer: IO
# Environment: Local
# Script Hierarchy: load
# Dependencies: Internal: io/resample, utils / External: soundfile, numpy
# Exposes: load
# Configuration: none
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from audio_arrange.io.resample import resample
from audio_arrange.utils import ensure_channels

logger = logging.getLogger(__name__)


def load(
    path: str | Path,
    target_sr: int | None = None,
    target_channels: int | None = None,
) -> tuple[np.ndarray, int]:
    """Load an audio file and return a float32 array with its sample rate.

    Supports all formats handled by libsndfile (WAV, FLAC, OGG, AIFF, etc.).
    For MP3 files, the optional ``[mp3]`` extra must be installed
    (``pip install 'audio-arrange[mp3]'``).

    If target_sr is provided and differs from the file's sample rate, the audio
    is resampled via scipy.signal.resample_poly. If target_channels is provided,
    the audio is converted to the requested channel count.

    Args:
        path: Path to the audio file.
        target_sr: Resample to this rate if given and different from file SR.
        target_channels: Convert to this channel count if given.

    Returns:
        Tuple of (audio_float32, sample_rate) where audio has shape
        (frames, channels) and sample_rate is the final sample rate.

    Raises:
        ImportError: If path ends with .mp3 and pedalboard is not installed.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path).expanduser().resolve()
    logger.debug(f"Loading audio from {path}.")

    if path.suffix.lower() == ".mp3":
        try:
            import pedalboard.io as pb_io  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "MP3 decode requires audio-arrange[mp3]: pip install 'audio-arrange[mp3]'"
            ) from exc
        with pb_io.AudioFile(str(path)) as af:
            audio = af.read(af.frames)
            file_sr = af.samplerate
        # pedalboard returns (channels, frames); transpose to (frames, channels)
        audio = audio.T.astype(np.float32)
    else:
        audio, file_sr = sf.read(str(path), dtype="float32", always_2d=True)

    logger.info(f"Loaded {path.name}: {audio.shape[0]} frames, {audio.shape[1]}ch, {file_sr} Hz.")

    effective_sr = file_sr
    if target_sr is not None and target_sr != file_sr:
        logger.debug(f"Resampling from {file_sr} to {target_sr} Hz.")
        audio = resample(audio, file_sr, target_sr)
        effective_sr = target_sr

    if target_channels is not None:
        audio = ensure_channels(audio, target_channels)

    return audio.astype(np.float32), effective_sr
