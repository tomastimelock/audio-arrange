# Manifest format reference

`audio-arrange` accepts a TOML manifest file for complex arrangements. Pass it with
`--manifest episode.toml`. The manifest is equivalent to the programmatic API — every
field maps directly to a `Timeline` method call.

---

## `[meta]`

Top-level render settings. All fields are optional; defaults match `RenderConfig`.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `sample_rate` | `int` | `48000` | Output sample rate in Hz |
| `channels` | `int` | `2` | Output channel count (1 = mono, 2 = stereo) |

```toml
[meta]
sample_rate = 48000
channels = 2
```

---

## `[[track]]`

Declares a named track with optional static gain. Tracks are also created implicitly when
referenced by `[[event]]` — explicit `[[track]]` entries are only needed when you want to
set track-level gain without knowing the events up front.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | `str` | required | Track identifier; referenced by events, ducks, crossfades |
| `gain_db` | `float` | `0.0` | Static gain applied to all events on this track |

```toml
[[track]]
name = "voice"
gain_db = 0.0

[[track]]
name = "music"
gain_db = -6.0
```

---

## `[[event]]`

Places a clip on a track at a timeline position. One `[[event]]` block per clip placement.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `clip` | `str` | required | Path to audio file (WAV, FLAC, OGG, AIFF; MP3 needs `[mp3]` extra) |
| `track` | `str` | required | Track name to place the clip on |
| `at` | `float` | required | Start position on the timeline, in seconds |
| `gain_db` | `float` | `0.0` | Per-event gain adjustment, in dB |
| `fade_in` | `float` | `0.0` | Fade-in duration, seconds (equal-power curve) |
| `fade_out` | `float` | `0.0` | Fade-out duration, seconds (equal-power curve) |
| `pan` | `float` | `0.0` | Stereo pan: `-1.0` = full left, `0.0` = centre, `+1.0` = full right |

```toml
[[event]]
clip = "narration_chapter1.wav"
track = "voice"
at = 0.0
fade_in = 0.05
fade_out = 0.1

[[event]]
clip = "music_bed.flac"
track = "music"
at = 0.0
gain_db = -3.0

[[event]]
clip = "transition_swoosh.wav"
track = "sfx"
at = 42.5
gain_db = -6.0
fade_out = 0.3
pan = 0.2
```

---

## `[[duck]]`

Configures automatic gain reduction on one track triggered by activity on another.
Delegates to `voice-duck` if the `[duck]` extra is installed; otherwise uses the internal
RMS envelope follower.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `target` | `str` | required | Track to reduce gain on (the ducked track) |
| `trigger` | `str` | required | Track whose level controls the ducking (usually voice) |
| `reduction_db` | `float` | `-12.0` | Gain reduction applied when trigger exceeds threshold |
| `attack` | `float` | `0.05` | Gain reduction onset time, seconds |
| `release` | `float` | `0.4` | Gain recovery time after trigger falls below threshold, seconds |
| `threshold_db` | `float` | `-40.0` | Trigger level threshold; trigger must exceed this to activate ducking |

```toml
[[duck]]
target = "music"
trigger = "voice"
reduction_db = -12.0
attack = 0.05
release = 0.4
threshold_db = -40.0
```

---

## `[[crossfade]]`

Applies a crossfade between two tracks at a specified timeline position. The crossfade
operates on the existing mix buffer in-place — both tracks must have events overlapping
the crossfade region.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `from_track` | `str` | required | Track being faded out |
| `to_track` | `str` | required | Track being faded in |
| `at` | `float` | required | Crossfade midpoint position, seconds |
| `duration` | `float` | required | Total crossfade length, seconds |
| `curve` | `str` | `"equal_power"` | Curve shape: `"equal_power"` or `"linear"` |

```toml
[[crossfade]]
from_track = "music_intro"
to_track = "music_main"
at = 30.0
duration = 4.0
curve = "equal_power"
```

---

## `[normalize]`

Applies integrated LUFS normalization after mixing. Requires the `[lufs]` extra
(`pip install "audio-arrange[lufs]"`). If `pyloudnorm` is not installed and this section
is present, render raises `ImportError` with installation instructions.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `target_lufs` | `float` | `-16.0` | Target integrated loudness in LUFS (`-16` = podcast, `-14` = YouTube, `-23` = EU broadcast) |
| `true_peak_dbfs` | `float` | `-1.0` | True-peak ceiling after normalization |

```toml
[normalize]
target_lufs = -16.0
true_peak_dbfs = -1.0
```

---

## Complete working example

The following manifest builds a 3-minute podcast episode: voice narration over a music
bed, one SFX transition, auto-ducking, and podcast-standard loudness normalization.

```toml
[meta]
sample_rate = 48000
channels = 2

[[track]]
name = "voice"
gain_db = 0.0

[[track]]
name = "music"
gain_db = -6.0

[[track]]
name = "sfx"
gain_db = -9.0

[[event]]
clip = "intro_music.flac"
track = "music"
at = 0.0
fade_in = 1.0

[[event]]
clip = "narration_part1.wav"
track = "voice"
at = 2.0
fade_in = 0.05
fade_out = 0.1

[[event]]
clip = "transition_swoosh.wav"
track = "sfx"
at = 65.0
gain_db = -3.0
fade_out = 0.2

[[event]]
clip = "narration_part2.wav"
track = "voice"
at = 68.0
fade_in = 0.05
fade_out = 0.5

[[event]]
clip = "outro_music.flac"
track = "music"
at = 155.0
fade_in = 2.0
fade_out = 4.0

[[duck]]
target = "music"
trigger = "voice"
reduction_db = -12.0
attack = 0.05
release = 0.4
threshold_db = -40.0

[normalize]
target_lufs = -16.0
true_peak_dbfs = -1.0
```

Render it:

```bash
audio-arrange --manifest episode.toml --output episode_01.wav
```
