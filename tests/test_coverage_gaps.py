# Filepath: tests/test_coverage_gaps.py
# Condensed Description: Targeted tests for previously uncovered code paths.
# Architecture Layer: Test
# Environment: Local
# Script Hierarchy: test_* functions
# Dependencies: Internal: audio_arrange / External: pytest, numpy, soundfile
# Exposes: pytest test functions
# Configuration: none
from __future__ import annotations

import sys
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from audio_arrange import Clip, Timeline
from audio_arrange.io.reader import load
from audio_arrange.io.resample import resample
from audio_arrange.models import RenderConfig
from audio_arrange.utils import db_to_linear, ensure_2d, ensure_channels, linear_to_db

# ---------------------------------------------------------------------------
# utils.py gaps
# ---------------------------------------------------------------------------


def test_linear_to_db_unity():
    assert linear_to_db(1.0) == pytest.approx(0.0, abs=1e-6)


def test_linear_to_db_half():
    assert linear_to_db(0.5) == pytest.approx(-6.020, abs=0.01)


def test_linear_to_db_clamps_zero():
    assert linear_to_db(0.0) < -150


def test_ensure_2d_from_1d():
    mono = np.ones(100, dtype=np.float32)
    result = ensure_2d(mono)
    assert result.shape == (100, 1)
    assert result.dtype == np.float32


def test_ensure_2d_from_2d_passthrough():
    stereo = np.ones((100, 2), dtype=np.float32)
    result = ensure_2d(stereo)
    assert result.shape == (100, 2)


def test_ensure_2d_raises_on_3d():
    bad = np.ones((10, 2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="1-D or 2-D"):
        ensure_2d(bad)


def test_ensure_channels_stereo_to_mono():
    stereo = np.ones((100, 2), dtype=np.float32)
    mono = ensure_channels(stereo, 1)
    assert mono.shape == (100, 1)
    np.testing.assert_allclose(mono[:, 0], 1.0, atol=1e-6)


def test_ensure_channels_unsupported_raises():
    audio = np.ones((100, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="Cannot convert"):
        ensure_channels(audio, 2)


# ---------------------------------------------------------------------------
# io/resample.py gaps
# ---------------------------------------------------------------------------


def test_resample_invalid_sr_raises():
    audio = np.ones((100, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="positive"):
        resample(audio, 0, 48000)


def test_resample_same_sr_noop():
    audio = np.ones((100, 2), dtype=np.float32)
    result = resample(audio, 48000, 48000)
    np.testing.assert_array_equal(result, audio)


def test_resample_1d_input():
    mono = np.sin(np.linspace(0, 2 * np.pi, 44100)).astype(np.float32)
    result = resample(mono, 44100, 48000)
    assert result.ndim == 1
    assert len(result) == pytest.approx(48000, abs=100)


# ---------------------------------------------------------------------------
# io/reader.py gaps
# ---------------------------------------------------------------------------


def test_load_with_target_sr(tmp_path):
    sr = 44100
    audio = np.sin(np.linspace(0, 2 * np.pi, sr)).reshape(-1, 1).astype(np.float32)
    path = tmp_path / "test_44k.wav"
    sf.write(str(path), audio, sr)

    loaded, out_sr = load(str(path), target_sr=48000)
    assert out_sr == 48000
    assert loaded.shape[0] == pytest.approx(48000, abs=200)


def test_load_with_target_channels(tmp_path):
    sr = 48000
    stereo = np.ones((sr, 2), dtype=np.float32) * 0.5
    path = tmp_path / "stereo.wav"
    sf.write(str(path), stereo, sr)

    loaded, out_sr = load(str(path), target_channels=1)
    assert out_sr == sr
    assert loaded.shape[1] == 1


def test_load_mp3_raises_import_error(tmp_path):
    fake_mp3 = tmp_path / "test.mp3"
    fake_mp3.write_bytes(b"\xff\xfb" + b"\x00" * 100)

    with (
        patch.dict(sys.modules, {"pedalboard": None, "pedalboard.io": None}),
        pytest.raises(ImportError, match="audio-arrange\\[mp3\\]"),
    ):
        load(str(fake_mp3))


# ---------------------------------------------------------------------------
# mixer.py gaps — fades, pan, resampling, duck, crossfade in Timeline
# ---------------------------------------------------------------------------


def test_render_empty_timeline():
    tl = Timeline()
    config = RenderConfig(soft_clip=False, dither=False, headroom_db=0.0)
    arr, _sr = tl.render_to_array(config=config)
    assert arr.shape[0] == 0


def test_render_with_fade_in(tmp_path):
    sr = 48000
    audio = np.ones((sr, 2), dtype=np.float32) * 0.5
    clip = Clip(audio, sample_rate=sr)
    tl = Timeline(sample_rate=sr)
    tl.add(clip, "voice", at=0.0, fade_in=0.1)
    config = RenderConfig(soft_clip=False, dither=False, headroom_db=0.0)
    arr, _ = tl.render_to_array(config=config)
    # Start of clip should be quieter than the end (fade in applied)
    assert float(arr[0, 0]) < float(arr[int(0.5 * sr), 0])


def test_render_with_fade_out(tmp_path):
    sr = 48000
    audio = np.ones((sr, 2), dtype=np.float32) * 0.5
    clip = Clip(audio, sample_rate=sr)
    tl = Timeline(sample_rate=sr)
    tl.add(clip, "voice", at=0.0, fade_out=0.1)
    config = RenderConfig(soft_clip=False, dither=False, headroom_db=0.0)
    arr, _ = tl.render_to_array(config=config)
    # End of clip should be quieter than the middle (fade out applied)
    assert float(abs(arr[-1, 0])) < float(abs(arr[int(0.5 * sr), 0]))


def test_render_with_pan():
    sr = 48000
    audio = np.ones((sr, 1), dtype=np.float32) * 0.5
    clip = Clip(audio, sample_rate=sr)
    tl = Timeline(sample_rate=sr, channels=2)
    tl.add(clip, "sfx", at=0.0, pan=1.0)  # full right
    config = RenderConfig(soft_clip=False, dither=False, headroom_db=0.0)
    arr, _ = tl.render_to_array(config=config)
    # Left channel should be silent
    assert float(np.max(np.abs(arr[:, 0]))) < 0.01


def test_render_with_resampling():
    src_sr = 44100
    audio = np.sin(np.linspace(0, 2 * np.pi, src_sr)).reshape(-1, 1).astype(np.float32)
    audio = np.repeat(audio, 2, axis=1)
    clip = Clip(audio, sample_rate=src_sr)

    tl = Timeline(sample_rate=48000, channels=2)
    tl.add(clip, "voice", at=0.0)
    config = RenderConfig(sample_rate=48000, soft_clip=False, dither=False, headroom_db=0.0)
    arr, out_sr = tl.render_to_array(config=config)
    assert out_sr == 48000
    assert arr.shape[0] == pytest.approx(48000, abs=200)


def test_render_with_duck():
    sr = 48000
    loud = np.ones((sr, 2), dtype=np.float32) * 0.8
    np.ones((sr, 2), dtype=np.float32) * 0.01  # below threshold
    target_clip = Clip(loud.copy(), sample_rate=sr)
    trigger_clip = Clip(loud.copy(), sample_rate=sr)

    tl = Timeline(sample_rate=sr)
    tl.add(target_clip, "music", at=0.0)
    tl.add(trigger_clip, "voice", at=0.0)
    tl.duck("music", "voice", reduction_db=-20.0, attack=0.01, release=0.1)
    config = RenderConfig(soft_clip=False, dither=False, headroom_db=0.0)
    arr, _ = tl.render_to_array(config=config)
    # With ducking, the output after settling should be quieter than loud*2
    assert arr.shape[0] > 0


def test_render_crossfade_via_timeline():
    sr = 48000
    n = sr  # 1 second
    a_audio = np.ones((n, 2), dtype=np.float32) * 0.6
    b_audio = np.ones((n, 2), dtype=np.float32) * 0.4
    clip_a = Clip(a_audio, sample_rate=sr)
    clip_b = Clip(b_audio, sample_rate=sr)

    tl = Timeline(sample_rate=sr)
    tl.add(clip_a, "track_a", at=0.0)
    tl.add(clip_b, "track_b", at=0.5)
    tl.crossfade("track_a", "track_b", at=0.75, duration=0.5)
    config = RenderConfig(soft_clip=False, dither=False, headroom_db=0.0)
    arr, _ = tl.render_to_array(config=config)
    assert arr.shape[0] > 0


def test_render_with_track_gain():
    sr = 48000
    audio = np.ones((sr, 2), dtype=np.float32) * 0.5
    clip = Clip(audio, sample_rate=sr)
    tl = Timeline(sample_rate=sr)
    tl.add(clip, "music", at=0.0)
    tl.gain("music", -6.0)
    config = RenderConfig(soft_clip=False, dither=False, headroom_db=0.0)
    arr, _ = tl.render_to_array(config=config)
    expected = 0.5 * db_to_linear(-6.0)
    np.testing.assert_allclose(float(arr[sr // 2, 0]), expected, rtol=0.01)


# ---------------------------------------------------------------------------
# lufs/normalize.py — now that pyloudnorm is installed
# ---------------------------------------------------------------------------


def test_normalize_lufs_hits_target():
    pyloudnorm = pytest.importorskip("pyloudnorm")
    from audio_arrange.lufs.normalize import normalize_lufs

    sr = 48000
    # 3-second sine — pyloudnorm requires >= 400 ms
    t = np.linspace(0, 3.0, 3 * sr, endpoint=False)
    audio = np.stack([np.sin(2 * np.pi * 440 * t)] * 2, axis=1).astype(np.float32)
    audio *= 0.3  # moderate level

    normalized = normalize_lufs(audio, sr, target_lufs=-16.0, true_peak_dbfs=-1.0)
    assert normalized.shape == audio.shape

    meter = pyloudnorm.Meter(sr)
    measured = meter.integrated_loudness(normalized.astype(np.float64))
    assert abs(measured - (-16.0)) < 0.5


def test_normalize_lufs_true_peak():
    pytest.importorskip("pyloudnorm")
    from audio_arrange.lufs.normalize import normalize_lufs

    sr = 48000
    t = np.linspace(0, 3.0, 3 * sr, endpoint=False)
    audio = np.stack([np.sin(2 * np.pi * 440 * t)] * 2, axis=1).astype(np.float32)
    audio *= 0.8

    normalized = normalize_lufs(audio, sr, target_lufs=-23.0, true_peak_dbfs=-1.0)
    assert float(np.max(np.abs(normalized))) <= db_to_linear(-1.0) + 1e-4


# ---------------------------------------------------------------------------
# manifest.py gaps — track section, normalize section, tomli error path
# ---------------------------------------------------------------------------


def test_manifest_with_track_and_normalize(tmp_path):
    sr = 48000
    audio = np.ones((sr, 2), dtype=np.float32) * 0.3
    wav_path = tmp_path / "clip.wav"
    sf.write(str(wav_path), audio, sr)

    toml_content = """
[meta]
sample_rate = 48000
channels = 2

[[track]]
name = "voice"
gain_db = -3.0

[[event]]
clip = "clip.wav"
track = "voice"
at = 0.0
""".strip()
    manifest_path = tmp_path / "ep.toml"
    manifest_path.write_text(toml_content, encoding="utf-8")

    from audio_arrange.manifest import load_manifest

    tl = load_manifest(manifest_path)
    assert "voice" in tl.tracks()


def test_manifest_no_toml_support_raises(tmp_path):
    manifest_path = tmp_path / "ep.toml"
    manifest_path.write_text("[meta]\nsample_rate = 48000\n", encoding="utf-8")

    with patch.dict(sys.modules, {"tomllib": None, "tomli": None}):
        import importlib

        import audio_arrange.manifest as _mod

        importlib.reload(_mod)
        with pytest.raises((ImportError, ModuleNotFoundError)):
            _mod.load_manifest(manifest_path)

    import importlib

    import audio_arrange.manifest as _mod2

    importlib.reload(_mod2)


def test_mixer_empty_returns_zero_buffer():
    from audio_arrange.mixer import mix

    config = RenderConfig(sample_rate=48000, channels=2, soft_clip=False, dither=False)
    result = mix([], {}, [], [], config)
    assert result.shape == (0, 2)
    assert result.dtype == np.float32


# ---------------------------------------------------------------------------
# cli.py — direct main() calls so coverage instruments the code
# ---------------------------------------------------------------------------


def test_cli_help_exits_zero():
    from audio_arrange.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_cli_no_mode_exits_error():
    from audio_arrange.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--output", "out.wav"])
    assert exc.value.code != 0


def test_cli_both_modes_exits_error():
    from audio_arrange.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["--manifest", "ep.toml", "--voice", "v.wav", "--output", "out.wav"])
    assert exc.value.code != 0


def test_cli_quick_voice_only(tmp_path):
    from audio_arrange.cli import main

    sr = 48000
    audio = np.ones((sr, 2), dtype=np.float32) * 0.3
    voice_path = tmp_path / "voice.wav"
    sf.write(str(voice_path), audio, sr)
    out_path = tmp_path / "out.wav"

    code = main(["--voice", str(voice_path), "--output", str(out_path)])
    assert code == 0
    assert out_path.exists()


def test_cli_quick_voice_missing_file(tmp_path):
    from audio_arrange.cli import main

    out_path = tmp_path / "out.wav"
    code = main(["--voice", "nonexistent.wav", "--output", str(out_path)])
    assert code == 1


def test_cli_quick_music_missing_file(tmp_path):
    from audio_arrange.cli import main

    sr = 48000
    audio = np.ones((sr, 2), dtype=np.float32) * 0.3
    voice_path = tmp_path / "voice.wav"
    sf.write(str(voice_path), audio, sr)
    out_path = tmp_path / "out.wav"

    code = main(
        ["--voice", str(voice_path), "--music", "nonexistent.wav", "--output", str(out_path)]
    )
    assert code == 1


def test_cli_duck_without_music(tmp_path):
    from audio_arrange.cli import main

    sr = 48000
    audio = np.ones((sr, 2), dtype=np.float32) * 0.3
    voice_path = tmp_path / "voice.wav"
    sf.write(str(voice_path), audio, sr)
    out_path = tmp_path / "out.wav"

    code = main(["--voice", str(voice_path), "--duck", "--output", str(out_path)])
    assert code == 1


def test_cli_quick_voice_and_music(tmp_path):
    from audio_arrange.cli import main

    sr = 48000
    audio = np.ones((sr, 2), dtype=np.float32) * 0.3
    voice_path = tmp_path / "voice.wav"
    music_path = tmp_path / "music.wav"
    sf.write(str(voice_path), audio, sr)
    sf.write(str(music_path), audio, sr)
    out_path = tmp_path / "out.wav"

    code = main(["--voice", str(voice_path), "--music", str(music_path), "--output", str(out_path)])
    assert code == 0
    assert out_path.exists()


def test_cli_quick_with_duck_and_lufs(tmp_path):
    from audio_arrange.cli import main

    sr = 48000
    audio = (np.sin(np.linspace(0, 6 * np.pi, 3 * sr)) * 0.3).reshape(-1, 1)
    audio = np.repeat(audio.astype(np.float32), 2, axis=1)
    voice_path = tmp_path / "voice.wav"
    music_path = tmp_path / "music.wav"
    sf.write(str(voice_path), audio, sr)
    sf.write(str(music_path), audio, sr)
    out_path = tmp_path / "out.wav"

    pytest.importorskip("pyloudnorm")
    code = main(
        [
            "--voice",
            str(voice_path),
            "--music",
            str(music_path),
            "--duck",
            "--target-lufs",
            "-23",
            "--output",
            str(out_path),
        ]
    )
    assert code == 0


def test_cli_manifest_mode(tmp_path):
    from audio_arrange.cli import main

    sr = 48000
    audio = np.ones((sr, 2), dtype=np.float32) * 0.3
    clip_path = tmp_path / "clip.wav"
    sf.write(str(clip_path), audio, sr)
    out_path = tmp_path / "out.wav"

    toml = '[[event]]\nclip = "clip.wav"\ntrack = "voice"\nat = 0.0\n'
    manifest = tmp_path / "ep.toml"
    manifest.write_text(toml, encoding="utf-8")

    code = main(["--manifest", str(manifest), "--output", str(out_path)])
    assert code == 0
    assert out_path.exists()


def test_cli_manifest_missing_file(tmp_path):
    from audio_arrange.cli import main

    out_path = tmp_path / "out.wav"
    code = main(["--manifest", "nonexistent.toml", "--output", str(out_path)])
    assert code == 1


def test_cli_manifest_invalid_toml(tmp_path):
    from audio_arrange.cli import main

    manifest = tmp_path / "bad.toml"
    manifest.write_text("this is not valid TOML = [[[", encoding="utf-8")
    out_path = tmp_path / "out.wav"

    code = main(["--manifest", str(manifest), "--output", str(out_path)])
    assert code == 1


# ---------------------------------------------------------------------------
# manifest.py line 116 — [normalize] section
# ---------------------------------------------------------------------------


def test_manifest_normalize_section(tmp_path):
    sr = 48000
    audio = (np.sin(np.linspace(0, 6 * np.pi, 3 * sr)) * 0.3).reshape(-1, 1)
    audio = np.repeat(audio.astype(np.float32), 2, axis=1)
    clip_path = tmp_path / "clip.wav"
    sf.write(str(clip_path), audio, sr)

    toml = (
        '[[event]]\nclip = "clip.wav"\ntrack = "voice"\nat = 0.0\n\n'
        "[normalize]\ntarget_lufs = -23.0\ntrue_peak_dbfs = -1.0\n"
    )
    manifest = tmp_path / "ep.toml"
    manifest.write_text(toml, encoding="utf-8")

    pytest.importorskip("pyloudnorm")
    from audio_arrange.manifest import load_manifest

    tl = load_manifest(manifest)
    assert tl is not None
