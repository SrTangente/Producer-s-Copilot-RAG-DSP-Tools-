"""Music theory helpers: keys, scales, chords from roman numerals, voicing."""

import math
import re
from dataclasses import dataclass
from typing import Literal

from app.tools import KEY_NAMES

NOTE_NAMES: list[str] = KEY_NAMES

_MAJOR_STEPS = [0, 2, 4, 5, 7, 9, 11]
_MINOR_STEPS = [0, 2, 3, 5, 7, 8, 10]
_LETTERS = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
_KEY_RE = re.compile(r"^([a-g])([#b]?)\s*(major|minor|maj|min|m)?$")
_ROMAN_RE = re.compile(r"^(VII|VI|IV|V|III|II|I|vii|vi|iv|v|iii|ii|i)(.*)$")
_DEGREES = {"i": 0, "ii": 1, "iii": 2, "iv": 3, "v": 4, "vi": 5, "vii": 6}


@dataclass(frozen=True)
class Key:
    """A musical key: tonic pitch class (0-11) and mode."""

    tonic: int
    mode: Literal["major", "minor"]

    @classmethod
    def parse(cls, text: str) -> "Key":
        """Parse "A minor", "Am", "F# major", "Bb minor" or "C" (major).

        Case-insensitive, so "CM" reads as C minor (the "m" is not case-sensitive).
        """
        match = _KEY_RE.match(text.strip().lower())
        if not match:
            raise ValueError(f"invalid key: {text!r}")
        letter, accidental, quality = match.groups()
        tonic = _LETTERS[letter] + {"#": 1, "b": -1, "": 0}[accidental]
        minor = quality in ("minor", "min", "m")
        return cls(tonic % 12, "minor" if minor else "major")

    def scale(self) -> list[int]:
        """The 7 pitch classes of the scale, starting on the tonic."""
        steps = _MINOR_STEPS if self.mode == "minor" else _MAJOR_STEPS
        return [(self.tonic + s) % 12 for s in steps]


def midi_to_hz(midi: float) -> float:
    """Frequency in Hz of a (possibly fractional) MIDI note number."""
    return 440.0 * 2.0 ** ((midi - 69) / 12)


def hz_to_midi(hz: float) -> float:
    """MIDI note number (fractional) of a frequency in Hz."""
    return 69 + 12 * math.log2(hz / 440.0)


def split_roman(roman: str) -> tuple[str, str]:
    """Split a roman-numeral chord into (numeral, suffix); raises ValueError if no numeral."""
    match = _ROMAN_RE.match(roman)
    if not match:
        raise ValueError(f"invalid roman numeral: {roman!r}")
    numeral, suffix = match.groups()
    return numeral, suffix


def chord(roman: str, key: Key) -> list[int]:
    """Pitch classes of a roman-numeral chord, root first, stacked upward.

    Numeral case sets triad quality (upper major, lower minor). Suffixes:
    7, maj7, 9, sus2, sus4, ° / dim. Raises ValueError if invalid.
    """
    numeral, suffix = split_roman(roman)
    if suffix not in ("", "7", "maj7", "9", "sus2", "sus4", "°", "dim"):
        raise ValueError(f"invalid chord suffix: {roman!r}")

    scale = key.scale()
    degree = _DEGREES[numeral.lower()]
    root = scale[degree]
    diminished = suffix in ("°", "dim")
    third = 3 if numeral.islower() else 4
    fifth = 6 if diminished else 7

    if suffix == "sus2":
        intervals = [0, 2, 7]
    elif suffix == "sus4":
        intervals = [0, 5, 7]
    else:
        intervals = [0, third, fifth]
        if suffix == "maj7":
            intervals.append(11)
        elif suffix in ("7", "9"):
            intervals.append((scale[(degree + 6) % 7] - scale[degree]) % 12)
        if suffix == "9":
            intervals.append((scale[(degree + 8) % 7] - scale[degree]) % 12)
    return [(root + i) % 12 for i in intervals]


def voice(pcs: list[int], low: int, high: int) -> list[int]:
    """Closed voicing: one MIDI note per pitch class within [low, high]."""
    if high - low < 12:
        raise ValueError("range must span at least an octave")
    classes = list(dict.fromkeys(p % 12 for p in pcs))
    candidates: list[list[int]] = []
    for bottom_pc in classes:
        start = low + (bottom_pc - low) % 12
        notes = [start]
        for pc in sorted((c for c in classes if c != bottom_pc),
                         key=lambda c, b=bottom_pc: (c - b) % 12):
            notes.append(notes[-1] + (pc - notes[-1]) % 12)
        if notes[-1] <= high:
            candidates.append(notes)
    if not candidates:
        raise ValueError("no voicing fits the range")
    return min(candidates, key=lambda n: (n[-1] - n[0], n[0]))


def snap_to_scale(midi: int, key: Key) -> int:
    """Nearest in-scale MIDI note; ties resolve to the lower note."""
    scale = set(key.scale())
    for offset in range(7):
        if (midi - offset) % 12 in scale:
            return midi - offset
        if (midi + offset) % 12 in scale:
            return midi + offset
    return midi
