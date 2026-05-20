# Filepath: src/audio_arrange/clip.py
# Condensed Description: Clip class with lazy audio loading from file path or numpy array, trim offsets, and property accessors.
# Architecture Layer: Core
# Environment: Local
# Script Hierarchy: Clip.__init__, Clip.samples, Clip.duration, Clip.channels, Clip.sample_rate
# Dependencies: Internal: io/reader, utils / External: numpy
# Exposes: Clip
# Configuration: none
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from audio_arrange.utils import ensure_2d

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class Clip:
    """An audio clip loaded from disk or constructed from a numpy array.

    When the source is a file path, the audio is loaded lazily on the first
    access to the `samples` property and cached for subsequent calls.
    When the source is a numpy array, the data is stored immediately.

    start_offset and end_offset define a trim window in seconds that is applied
    when the samples are first accessed.
    """

    def __init__(
        self,
        source: str | Path | np.ndarray,
        sample_rate: int | None = None,
        start_offset: float = 0.0,
        end_offset: float | None = None,
    ) -> None:
        """Initialise a Clip from a file path or numpy array.

        Args:
            source: Audio source — either a path to an audio file or a float32
                numpy array with shape (frames,) or (frames, channels).
            sample_rate: Required when source is np.ndarray; ignored for file
                paths (the file's SR is used).
            start_offset: Trim this many seconds from the beginning.
            end_offset: Trim this many seconds from the end; None means no trim.

        Raises:
            ValueError: If source is np.ndarray and sample_rate is not given.
            TypeError: If source is neither a path-like nor an ndarray.
        """
        self._start_offset = start_offset
        self._end_offset = end_offset
        self._samples_cache: np.ndarray | None = None

        if isinstance(source, np.ndarray):
            if sample_rate is None:
                raise ValueError(
                    "sample_rate is required when source is a numpy array. "
                    "Pass sample_rate=<your_sr> to Clip()."
                )
            self._sr = int(sample_rate)
            raw = ensure_2d(source.astype(np.float32))
            self._samples_cache = self._apply_trim(raw, self._sr)
            self._path: Path | None = None
        elif isinstance(source, (str, Path)):
            self._path = Path(source).expanduser().resolve()
            self._sr_from_file: int | None = None
            if sample_rate is not None:
                logger.debug(
                    f"sample_rate={sample_rate} provided for file Clip — "
                    "it will be overridden by the file's actual sample rate."
                )
            self._sr = 0  # populated on first samples access
        else:
            raise TypeError(
                f"source must be a str, Path, or np.ndarray, got {type(source).__name__}. "
                "Pass a file path or a pre-loaded numpy array."
            )

    def _apply_trim(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Apply start_offset and end_offset trim to a loaded audio array."""
        start_frame = int(self._start_offset * sr)
        if self._end_offset is not None:
            end_frame = audio.shape[0] - int(self._end_offset * sr)
        else:
            end_frame = audio.shape[0]
        start_frame = max(0, min(start_frame, audio.shape[0]))
        end_frame = max(start_frame, min(end_frame, audio.shape[0]))
        return audio[start_frame:end_frame]

    @property
    def samples(self) -> np.ndarray:
        """Return the audio samples as a float32 (frames, channels) array.

        Loads and caches the audio from disk on first call when the source is a
        file path. Subsequent calls return the cached result.
        """
        if self._samples_cache is None:
            from audio_arrange.io.reader import load

            logger.debug(f"Lazy-loading clip from {self._path}.")
            audio, sr = load(str(self._path))
            self._sr = sr
            audio = ensure_2d(audio)
            self._samples_cache = self._apply_trim(audio, sr)
        return self._samples_cache

    @property
    def duration(self) -> float:
        """Duration of the (trimmed) clip in seconds."""
        return self.samples.shape[0] / self.sample_rate

    @property
    def channels(self) -> int:
        """Number of audio channels in the clip."""
        return self.samples.shape[1]

    @property
    def sample_rate(self) -> int:
        """Sample rate of the clip in Hz."""
        if self._sr == 0:
            # Trigger lazy load to populate _sr
            _ = self.samples
        return self._sr
