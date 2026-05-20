# Filepath: src/audio_arrange/mixer.py
# Condensed Description: Pure-numpy single-pass mix engine that allocates one output buffer and accumulates all events.
# Architecture Layer: Core
# Environment: Local
# Script Hierarchy: mix
# Dependencies: Internal: models, effects/gain, effects/pan, effects/crossfade, effects/duck, utils / External: numpy
# Exposes: mix
# Configuration: RenderConfig
from __future__ import annotations

import logging

import numpy as np

from audio_arrange.effects.crossfade import apply_crossfade
from audio_arrange.effects.duck import apply_duck, duck_gain_curve
from audio_arrange.effects.gain import apply_gain, fade_in_envelope, fade_out_envelope
from audio_arrange.effects.pan import apply_pan
from audio_arrange.io.resample import resample
from audio_arrange.models import Event, RenderConfig
from audio_arrange.utils import db_to_linear, ensure_channels, tpdf_dither

logger = logging.getLogger(__name__)


def mix(
    events: list[Event],
    track_gains: dict[str, float],
    crossfade_ops: list[dict],
    duck_ops: list[dict],
    config: RenderConfig,
) -> np.ndarray:
    """Mix all events into a single float32 stereo (or mono) buffer.

    Processing steps per event:
    1. Resample to config.sample_rate if needed.
    2. Apply combined event + track gain.
    3. Apply fade-in / fade-out envelopes.
    4. Apply pan.
    5. Accumulate into output buffer.

    After all events are placed:
    6. Apply duck_ops via the internal RMS ducker.
    7. Apply crossfade_ops to buffer regions.
    8. Optional soft clip (tanh), headroom limit, and TPDF dither.

    Args:
        events: List of Event instances to render.
        track_gains: Mapping of track name to static gain in dB.
        crossfade_ops: List of crossfade parameter dicts; each must contain
            keys: from_start, to_start, n_frames, curve.
        duck_ops: List of duck parameter dicts; each must contain keys:
            target_frames (start, end), trigger_frames (start, end),
            reduction_db, attack, release, threshold_db.
        config: RenderConfig controlling sample rate, channels, headroom, etc.

    Returns:
        float32 buffer of shape (total_frames, config.channels).
    """
    # Performance note: single-pass accumulation; no per-sample Python loops.
    if not events:
        return np.zeros((0, config.channels), dtype=np.float32)

    # --- 1. Compute total output length ---
    total_frames = 0
    for event in events:
        clip_frames = event.clip.samples.shape[0]
        if event.clip.sample_rate != config.sample_rate:
            # Estimate resampled length
            ratio = config.sample_rate / event.clip.sample_rate
            clip_frames = int(clip_frames * ratio) + 1
        end_frame = int(event.at * config.sample_rate) + clip_frames
        total_frames = max(total_frames, end_frame)

    buffer = np.zeros((total_frames, config.channels), dtype=np.float32)
    logger.debug(f"Allocated mix buffer: {total_frames} frames x {config.channels} ch.")

    # --- 2. Place events ---
    sorted_events = sorted(events, key=lambda e: e.at)
    for event in sorted_events:
        clip = event.clip
        audio = clip.samples.astype(np.float32)

        # Resample if needed
        if clip.sample_rate != config.sample_rate:
            audio = resample(audio, clip.sample_rate, config.sample_rate)

        # Combine event gain + track gain
        total_gain_db = event.gain_db + track_gains.get(event.track, 0.0)
        if total_gain_db != 0.0:
            audio = apply_gain(audio, total_gain_db)

        # Fade in
        if event.fade_in > 0.0:
            fade_frames = min(int(event.fade_in * config.sample_rate), audio.shape[0])
            if fade_frames > 0:
                env = fade_in_envelope(fade_frames)
                audio[:fade_frames] *= env[:, np.newaxis]

        # Fade out
        if event.fade_out > 0.0:
            fade_frames = min(int(event.fade_out * config.sample_rate), audio.shape[0])
            if fade_frames > 0:
                env = fade_out_envelope(fade_frames)
                audio[-fade_frames:] *= env[:, np.newaxis]

        # Pan (normalise to stereo)
        audio = ensure_channels(audio, config.channels)
        if config.channels == 2 and event.pan != 0.0:
            audio = apply_pan(audio, event.pan)

        # Accumulate
        start_frame = int(event.at * config.sample_rate)
        n = audio.shape[0]
        end_frame = min(start_frame + n, total_frames)
        actual_n = end_frame - start_frame
        buffer[start_frame:end_frame] += audio[:actual_n]

    # --- 3. Duck ops ---
    for duck_op in duck_ops:
        target_start = duck_op["target_start"]
        target_end = duck_op["target_end"]
        trigger_start = duck_op["trigger_start"]
        trigger_end = duck_op["trigger_end"]

        trigger_audio = buffer[trigger_start:trigger_end]
        if trigger_audio.shape[1] > 1:
            trigger_mono = trigger_audio.mean(axis=1)
        else:
            trigger_mono = trigger_audio[:, 0]

        gain_curve = duck_gain_curve(
            trigger=trigger_mono,
            sample_rate=config.sample_rate,
            reduction_db=duck_op.get("reduction_db", -12.0),
            attack=duck_op.get("attack", 0.05),
            release=duck_op.get("release", 0.4),
            threshold_db=duck_op.get("threshold_db", -40.0),
        )

        t_region = buffer[target_start:target_end]
        if len(gain_curve) != t_region.shape[0]:
            min_len = min(len(gain_curve), t_region.shape[0])
            gain_curve = gain_curve[:min_len]
            t_region = t_region[:min_len]

        buffer[target_start : target_start + len(gain_curve)] = apply_duck(t_region, gain_curve)

    # --- 4. Crossfade ops ---
    for cf_op in crossfade_ops:
        apply_crossfade(
            buffer=buffer,
            from_start=cf_op["from_start"],
            to_start=cf_op["to_start"],
            n_frames=cf_op["n_frames"],
            curve=cf_op.get("curve", "equal_power"),
        )

    # --- 5. Final pass: soft clip, headroom, dither ---
    if config.soft_clip:
        # tanh soft clip: factor chosen so that the output clips at exactly 0 dBFS
        # then scaled back; we use a factor=1.0 which means tanh(1)=0.76 at 0 dBFS input
        # Use factor that maps 1.0 input to ~1.0 output (near-transparent below threshold)
        factor = 1.0
        buffer = np.tanh(buffer * factor).astype(np.float32)

    headroom = db_to_linear(config.headroom_db)
    buffer = np.clip(buffer * headroom, -1.0, 1.0).astype(np.float32)

    if config.dither:
        noise = tpdf_dither(buffer.shape, 16)
        buffer = np.clip(buffer + noise, -1.0, 1.0).astype(np.float32)

    logger.info(
        f"Mix complete: {total_frames} frames, {config.channels} ch, {config.sample_rate} Hz."
    )
    return buffer
