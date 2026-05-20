# Filepath: tests/test_timeline_basic.py
# Condensed Description: Tests for Timeline event management, track listing, duration, and events() accessor.
# Architecture Layer: Test
# Environment: Local
# Script Hierarchy: test_timeline_* functions
# Dependencies: Internal: audio_arrange.timeline, audio_arrange.models / External: pytest, numpy
# Exposes: pytest test functions
# Configuration: none
from __future__ import annotations

import pytest

from audio_arrange.models import Event
from audio_arrange.timeline import Timeline


def test_add_event_returns_event(stereo_clip) -> None:
    """tl.add(clip, 'voice', at=0) returns an Event instance."""
    tl = Timeline()
    result = tl.add(stereo_clip, "voice", at=0.0)
    assert isinstance(result, Event)


def test_tracks_list_populated(stereo_clip) -> None:
    """After adding to 'voice' and 'music', tl.tracks() == ['voice', 'music']."""
    tl = Timeline()
    tl.add(stereo_clip, "voice", at=0.0)
    tl.add(stereo_clip, "music", at=0.0)
    assert tl.tracks() == ["voice", "music"]


def test_duration_from_latest_event(stereo_clip) -> None:
    """Timeline.duration >= clip.duration after adding a clip at t=0."""
    tl = Timeline()
    tl.add(stereo_clip, "voice", at=0.0)
    assert tl.duration >= stereo_clip.duration


def test_duration_accounts_for_start_offset(stereo_clip) -> None:
    """Duration is computed as at + clip.duration, so offset clips push duration out."""
    tl = Timeline()
    tl.add(stereo_clip, "voice", at=2.0)
    # at=2.0 + 1.0s clip => duration should be at least 3.0
    assert tl.duration >= 3.0 - 1e-3


def test_events_filter_by_track(stereo_clip) -> None:
    """tl.events('voice') returns only voice events."""
    tl = Timeline()
    tl.add(stereo_clip, "voice", at=0.0)
    tl.add(stereo_clip, "music", at=0.0)
    voice_events = tl.events("voice")
    assert len(voice_events) == 1
    assert all(e.track == "voice" for e in voice_events)


def test_multiple_tracks_independent(stereo_clip) -> None:
    """Two tracks exist independently; events() returns all, events('music') returns music-only."""
    tl = Timeline()
    tl.add(stereo_clip, "voice", at=0.0)
    tl.add(stereo_clip, "music", at=0.0)
    tl.add(stereo_clip, "music", at=1.0)

    all_events = tl.events()
    assert len(all_events) == 3

    music_events = tl.events("music")
    assert len(music_events) == 2
    assert all(e.track == "music" for e in music_events)


def test_events_returns_all_when_no_track_filter(stereo_clip) -> None:
    """tl.events() with no argument returns every event across all tracks."""
    tl = Timeline()
    tl.add(stereo_clip, "a", at=0.0)
    tl.add(stereo_clip, "b", at=0.0)
    tl.add(stereo_clip, "c", at=0.0)
    assert len(tl.events()) == 3


def test_empty_timeline_duration_is_zero() -> None:
    """An empty Timeline has duration == 0.0."""
    tl = Timeline()
    assert tl.duration == pytest.approx(0.0)


def test_empty_timeline_tracks_is_empty() -> None:
    """An empty Timeline has no tracks."""
    tl = Timeline()
    assert tl.tracks() == []
