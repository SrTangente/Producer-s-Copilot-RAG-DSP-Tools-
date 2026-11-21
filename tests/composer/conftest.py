"""Shared composer fixtures."""

import pytest

from app.composer.brief import SongBrief
from app.composer.genres import GENRES, TrackSpec
from app.composer.score import Note, Score, ScoreTrack, SectionPlan
from app.composer.theory import Key


@pytest.fixture
def brief_am_house():
    """A minor house brief with the genre's default instruments."""
    return SongBrief(
        genre="house", bpm=124, key=Key.parse("A minor"), mood="driving", energy=0.7,
        brightness=0.6, duration_s=90, instruments=[t.id for t in GENRES["house"].default_tracks],
        motif=None, seed=1)


@pytest.fixture
def score_from_fixture():
    """Two bars (8 beats) in A minor with out-of-range, out-of-key and out-of-time notes."""
    bass = ScoreTrack(TrackSpec("bass", "bass", "sub_bass"), [
        Note(0.0, 1.0, 45, 0.8),    # A2: fine
        Note(1.0, 1.0, 70, 0.8),    # too high for bass
        Note(2.0, 1.0, 42, 0.8),    # F#2: out of key
        Note(3.0, 1.0, 20, 0.8),    # too low
        Note(9.0, 1.0, 45, 0.8),    # starts after the end
        Note(-1.0, 1.0, 45, 0.8),   # starts before the start
    ])
    lead = ScoreTrack(TrackSpec("lead", "lead", "saw_lead"), [
        Note(0.0, 1.0, 100, 0.8),   # too high
        Note(4.0, 1.0, 61, 0.8),    # C#4: out of key
        Note(5.0, 1.0, 61, 0.8, chord_tone=True),  # kept: chord at bar 1 is "V7"
    ])
    kick = ScoreTrack(TrackSpec("kick", "kick", "kick_house"), [Note(0.0, 0.25, 36, 1.0)])
    return Score(
        bpm=120.0, key=Key.parse("A minor"),
        sections=[SectionPlan("A", 2, 0.5, ["i", "V7"], ["bass", "lead", "kick"])],
        tracks=[bass, lead, kick], automations=[], reasons=[], total_beats=8.0)
