"""Shared pieces of the note generators: section spans, song context, chord tones, swing.

The generators themselves live in parts_rhythm (drums, bass) and parts_melody (chords,
motif, melody). Every generator emits notes that are inside the song, inside the role's
range and in key (chord tones of suffixed chords excepted), so validate_score has nothing
to fix.
"""

import random
from dataclasses import dataclass

from app.composer.genres import Genre
from app.composer.score import BEATS_PER_BAR, Note, SectionPlan
from app.composer.theory import Key, chord, split_roman

DRUM_PITCHES = {"kick": 36, "snare": 38, "clap": 39, "hat_closed": 42, "hat_open": 46}
MELODIC_ROLES = ("lead", "pluck")
CHORD_ROLES = ("pad", "keys")
CONTRAST_SECTIONS = ("b", "chorus", "hook", "bridge", "break", "peak")
ENDING = "ending"  # the final held tonic after the outro
STEP = 0.25  # a 16th note, in beats


@dataclass(frozen=True)
class Span:
    """A section placed in time, with what the generators need to know about its context."""

    section: SectionPlan
    start: float
    next_energy: float | None  # None for the last section
    roles: frozenset[str]  # roles of the tracks playing in this section

    @property
    def beats(self) -> float:
        return self.section.bars * BEATS_PER_BAR

    @property
    def is_ending(self) -> bool:
        return self.section.name == ENDING

    def bar_start(self, bar: int) -> float:
        return self.start + bar * BEATS_PER_BAR

    def roman(self, bar: int) -> str:
        chords = self.section.chords
        return chords[bar % len(chords)]


@dataclass
class Context:
    """Song-wide inputs shared by every generator."""

    key: Key
    genre: Genre
    brightness: float
    rng: random.Random


def chord_tones(roman: str, key: Key) -> list[int]:
    """Pitch classes of a chord the score may use: all of them for suffixed chords
    (the validator keeps those), only the in-scale ones otherwise (e.g. no raised
    leading tone for a plain V in minor)."""
    pcs = chord(roman, key)
    if split_roman(roman)[1]:
        return pcs
    scale = set(key.scale())
    return [p for p in pcs if p in scale]


def swing_offset(beat_in_bar: float, genre: Genre) -> float:
    """Where a grid position lands once swung. Odd 16ths (the 2nd and 4th of each beat) move
    by swing/12 beats; with an 8th swing unit the off-beat 8ths also move, by swing/6 beats.
    Swing 1.0 is a full triplet feel."""
    steps = beat_in_bar / STEP
    if abs(steps - round(steps)) > 1e-6:
        return beat_in_bar
    step = round(steps)
    if genre.swing_unit == 8 and step % 4 == 2:
        return beat_in_bar + genre.swing / 6
    if step % 2 == 1:
        return beat_in_bar + genre.swing / 12
    return beat_in_bar


def velocity(value: float) -> float:
    return round(min(1.0, max(0.05, value)), 3)


def energy_gain(span: Span) -> float:
    return 0.8 + 0.2 * span.section.energy


def texture_notes(role: str, span: Span) -> list[Note]:
    """Texture: one held note per section. FX: a riser over the last 2 bars before a lift."""
    if role == "texture":
        return [Note(span.start, span.beats, 60, 0.6)]
    lift = span.next_energy is not None and span.next_energy > span.section.energy + 0.2
    if role == "fx" and lift and span.section.bars >= 2:
        return [Note(span.start + span.beats - 2 * BEATS_PER_BAR, 2 * BEATS_PER_BAR, 60, 0.7)]
    return []
