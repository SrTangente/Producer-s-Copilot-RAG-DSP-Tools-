"""Note generators, one per role, used by expand_plan.

Every generator emits notes that are inside the song, inside the role's range and in key
(chord tones of suffixed chords excepted), so validate_score has nothing to fix.
"""

import math
import random
from dataclasses import dataclass

from app.composer.genres import Genre
from app.composer.score import BEATS_PER_BAR, Note, SectionPlan
from app.composer.theory import Key, chord, snap_to_scale, split_roman, voice

DRUM_PITCHES = {"kick": 36, "snare": 38, "clap": 39, "hat_closed": 42, "hat_open": 46}
MELODIC_ROLES = ("lead", "pluck")
CHORD_ROLES = ("pad", "keys")
CONTRAST_SECTIONS = ("b", "chorus", "hook", "bridge", "break", "peak")
MAX_MOTIF_BARS = 4

_STEP = 0.25  # a 16th note, in beats
_DRUM_VELOCITY = {"kick": 0.95, "snare": 0.9, "clap": 0.85, "hat_closed": 0.7, "hat_open": 0.65}
_OPENING_CELLS = {  # onsets (beats) of a motif's first bar, by energy
    "calm": ((0, 2, 3), (0, 1.5, 2, 3)),
    "mid": ((0, 1, 1.5, 2, 3), (0, 0.75, 1.5, 2, 3), (0, 0.5, 1, 2, 2.5, 3)),
    "busy": ((0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5), (0, 0.75, 1.5, 2, 2.75, 3.5)),
}
_CADENCE_CELLS = ((0, 1, 2), (0, 0.5, 1, 2), (0, 1.5, 2), (0, 0.75, 1.5, 2))  # ends on beat 3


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


def swing_offset(beat_in_bar: float, swing: float) -> float:
    """Delay odd 16ths (the 2nd and 4th of each beat); swing 1.0 is a full triplet feel."""
    steps = beat_in_bar / _STEP
    if abs(steps - round(steps)) < 1e-6 and round(steps) % 2 == 1:
        return beat_in_bar + swing / 12
    return beat_in_bar


def _velocity(value: float) -> float:
    return round(min(1.0, max(0.05, value)), 3)


def _energy_gain(span: Span) -> float:
    return 0.8 + 0.2 * span.section.energy


# --- drums -------------------------------------------------------------------------------

def _accent(role: str, step: int) -> float:
    if role in ("snare", "clap", "hat_open"):
        return 1.0
    if step % 4 == 0:
        return 1.0
    return 0.8 if step % 2 == 0 else 0.7


def _fill(role: str, hits: list[tuple[float, float]], span: Span,
          pattern: dict[str, list[int]]) -> list[tuple[float, float]]:
    """Rework the last bar of a section: a roll on the lead fill voice, kick out before a lift."""
    playing = [r for r in ("snare", "clap", "hat_closed") if r in span.roles and pattern.get(r)]
    lead = playing[0] if playing else None
    if role == lead and role in ("snare", "clap"):
        roll = (8, 10, 12, 13, 14, 15)
        return [h for h in hits if h[0] < 2] + [
            (s * _STEP, 0.5 + 0.5 * i / (len(roll) - 1)) for i, s in enumerate(roll)]
    if role == lead:  # hats only: a 16th run over the last beat
        return [h for h in hits if h[0] < 3] + [(s * _STEP, 0.5 + 0.1 * i)
                                                for i, s in enumerate(range(12, 16))]
    lift = span.next_energy is not None and span.next_energy > span.section.energy + 0.25
    if role == "kick" and lift:
        return [h for h in hits if h[0] < 2]
    return hits


def drum_notes(role: str, span: Span, ctx: Context) -> list[Note]:
    """The genre's pattern for this section, swung, humanized, with a fill before a change."""
    patterns = ctx.genre.drum_patterns
    pattern = patterns.get(span.section.name, patterns.get("default", {}))
    steps = pattern.get(role, [])
    if not steps:
        return []
    ghosts = [s for s in (7, 15) if s not in steps] if role == "hat_closed" else []
    base = _DRUM_VELOCITY[role] * _energy_gain(span)
    notes = []
    for bar in range(span.section.bars):
        hits = [(s * _STEP, _accent(role, s)) for s in steps]
        if span.section.energy >= 0.8:
            hits += [(s * _STEP, 0.5) for s in ghosts]
        if bar == span.section.bars - 1 and span.next_energy is not None:
            hits = _fill(role, hits, span, pattern)
        elif ctx.genre.id == "trap" and role == "hat_closed" and bar % 4 == 3:
            hits = [h for h in hits if h[0] < 3] + [(3 + i / 6, 0.6 + 0.08 * i) for i in range(6)]
        for pos, accent in sorted(hits):
            vel = base * accent * (1 + ctx.rng.uniform(-0.1, 0.1))
            start = span.bar_start(bar) + swing_offset(pos, ctx.genre.swing)
            dur = 0.5 if role == "hat_open" else _STEP
            notes.append(Note(round(start, 4), dur, DRUM_PITCHES[role], _velocity(vel)))
    return notes


# --- bass --------------------------------------------------------------------------------

def bass_notes(span: Span, ctx: Context) -> list[Note]:
    """Chord root on every step of the genre's bass pattern; 808s an octave down in trap."""
    pattern = sorted(ctx.genre.bass_pattern) or [0]
    if span.section.energy < 0.5:
        pattern = pattern[:1]  # calm sections: one long root per bar
    notes = []
    for bar in range(span.section.bars):
        root = chord(span.roman(bar), ctx.key)[0]
        pitch = 40 + (root - 40) % 12  # E2..D#3
        if ctx.genre.id == "trap":
            pitch -= 12  # E1..D#2, 808 register
        for i, step in enumerate(pattern):
            nxt = pattern[i + 1] if i + 1 < len(pattern) else 16
            note_pitch = pitch
            if ctx.genre.id == "synthwave" and i % 2 == 1 and pitch + 12 <= 55:
                note_pitch = pitch + 12  # octave-bouncing synthwave bass
            start = span.bar_start(bar) + swing_offset(step * _STEP, ctx.genre.swing)
            vel = (0.8 if i == 0 else 0.7) * _energy_gain(span)
            notes.append(Note(round(start, 4), round(max(0.2, (nxt - step) * _STEP * 0.9), 4),
                              note_pitch, _velocity(vel), chord_tone=True))
    return notes


# --- pads and keys -----------------------------------------------------------------------

def _voicings(pcs: list[int], low: int, high: int) -> list[list[int]]:
    """Every closed voicing (each inversion, each octave) that fits in [low, high]."""
    classes = list(dict.fromkeys(p % 12 for p in pcs))
    found = []
    for bottom in classes:
        rest = sorted((c for c in classes if c != bottom), key=lambda c, b=bottom: (c - b) % 12)
        start = low + (bottom - low) % 12
        while True:
            notes = [start]
            for pc in rest:
                notes.append(notes[-1] + (pc - notes[-1]) % 12)
            if notes[-1] > high:
                break
            found.append(notes)
            start += 12
    return found


def _movement(new: list[int], old: list[int]) -> int:
    return (sum(min(abs(n - o) for o in old) for n in new)
            + sum(min(abs(n - o) for n in new) for o in old))


def lead_voices(pcs: list[int], low: int, high: int, prev: list[int] | None) -> list[int]:
    """The voicing closest to the previous one (voice leading); voice() for the first."""
    if prev is None:
        return voice(pcs, low, high)
    return min(_voicings(pcs, low, high), key=lambda v: (_movement(v, prev), v[0]))


def chord_window(role: str, brightness: float) -> tuple[int, int]:
    """Register for chords: brighter songs voice higher."""
    low = (50 if role == "pad" else 52) + round(6 * brightness)
    return low, low + 19


@dataclass
class Voicer:
    """Remembers the last voicing of a track so the next chord moves as little as possible."""

    role: str
    prev: list[int] | None = None

    def notes(self, span: Span, ctx: Context) -> list[Note]:
        low, high = chord_window(self.role, ctx.brightness)
        vel = _velocity((0.45 if self.role == "pad" else 0.55) + 0.3 * span.section.energy)
        notes: list[Note] = []
        held: list[Note] = []
        for bar in range(span.section.bars):
            roman = span.roman(bar)
            if self.role == "pad" and held and bar > 0 and roman == span.roman(bar - 1):
                for note in held:  # same chord again: tie it over
                    note.dur += BEATS_PER_BAR
                continue
            self.prev = lead_voices(chord_tones(roman, ctx.key), low, high, self.prev)
            held = self._bar(span, bar, ctx, vel)
            notes += held
        return notes

    def _bar(self, span: Span, bar: int, ctx: Context, vel: float) -> list[Note]:
        voicing = self.prev or []
        t0 = span.bar_start(bar)
        if self.role == "pad":
            return [Note(t0, BEATS_PER_BAR, p, vel, chord_tone=True) for p in voicing]
        if ctx.genre.id == "ambient":  # slow bell arpeggio, faster when the music lifts
            per_beat = 2 if span.section.energy >= 0.7 else 1
            count = BEATS_PER_BAR * per_beat
            return [Note(round(t0 + i / per_beat, 4), 2.0 if i < count - 1 else 1.0,
                         voicing[i % len(voicing)], vel, chord_tone=True) for i in range(count)]
        if ctx.genre.id == "lofi":  # strummed Rhodes, a second hit on the "and" of 3
            hits = [(0.0, 2.5), (2.5, 1.5)] if span.section.energy >= 0.5 else [(0.0, 4.0)]
            strum = 0.03
        else:
            hits, strum = [(0.0, 1.5), (2.0, 1.5)], 0.0
        notes = []
        for pos, dur in hits:
            start = t0 + swing_offset(pos, ctx.genre.swing)
            notes += [Note(round(start + strum * i, 4), dur - strum * i, p, vel, chord_tone=True)
                      for i, p in enumerate(voicing)]
        return notes


def arpeggio_notes(span: Span, ctx: Context, low: int, high: int) -> list[Note]:
    """8th-note arpeggio over each bar's chord (a pluck under a separate lead)."""
    notes = []
    vel = _velocity(0.6 * _energy_gain(span))
    for bar in range(span.section.bars):
        voicing = voice(chord_tones(span.roman(bar), ctx.key), low, high)
        order = voicing + voicing[-2:0:-1]
        for i in range(8):
            start = span.bar_start(bar) + swing_offset(i * 0.5, ctx.genre.swing)
            notes.append(Note(round(start, 4), 0.45, order[i % len(order)], vel, chord_tone=True))
    return notes


# --- melody ------------------------------------------------------------------------------

def _offsets(key: Key) -> list[int]:
    return [(p - key.tonic) % 12 for p in key.scale()]


def to_degree(pitch: int, key: Key) -> int:
    """Absolute scale degree of an in-scale pitch (7 per octave)."""
    octave, offset = divmod(pitch - key.tonic, 12)
    return octave * 7 + _offsets(key).index(offset)


def from_degree(degree: int, key: Key) -> int:
    octave, index = divmod(degree, 7)
    return key.tonic + 12 * octave + _offsets(key)[index]


def _fold(pitch: int, low: int, high: int) -> int:
    while pitch < low:
        pitch += 12
    while pitch > high:
        pitch -= 12
    return pitch


def prepare_motif(motif: list[tuple[float, float, int]], key: Key, low: int,
                  high: int) -> list[tuple[float, float, int]]:
    """Quantize to 16ths, start at 0, snap into the key, move by octaves into [low, high]."""
    notes: list[tuple[float, float, int]] = []
    t0 = min(s for s, _, _ in motif)
    for start, dur, pitch in sorted(motif):
        s = round((start - t0) / _STEP) * _STEP
        if s >= MAX_MOTIF_BARS * BEATS_PER_BAR or (notes and notes[-1][0] == s):
            continue
        notes.append((s, max(_STEP, round(dur / _STEP) * _STEP), snap_to_scale(pitch, key)))
    shift = min((0, 12, -12, 24, -24, 36, -36),
                key=lambda k: sum(not low <= p + k <= high for _, _, p in notes))
    return [(s, d, _fold(p + shift, low, high)) for s, d, p in notes]


def motif_bars(motif: list[tuple[float, float, int]]) -> int:
    end = max(s + d for s, d, _ in motif)
    return max(1, min(MAX_MOTIF_BARS, math.ceil(end / BEATS_PER_BAR - 1e-9)))


def generate_motif(key: Key, romans: list[str], window: tuple[int, int], energy: float,
                   rng: random.Random) -> list[tuple[float, float, int]]:
    """A 2-bar scale walk: chord tones on beats 1 and 3, steps of a 2nd or 3rd between them,
    rising over the first bar and resolving to the chord's root or third at the end."""
    level = "calm" if energy < 0.4 else "mid" if energy < 0.7 else "busy"
    onsets = [float(t) for t in rng.choice(_OPENING_CELLS[level])]
    onsets += [4.0 + t for t in rng.choice(_CADENCE_CELLS)]
    lo = to_degree(snap_up(window[0], key), key)
    hi = to_degree(snap_down(window[1], key), key)

    def tones(bar: int, only: int | None = None) -> list[int]:
        pcs = chord_tones(romans[bar % len(romans)], key)[:only]
        return [d for d in range(lo, hi + 1) if from_degree(d, key) % 12 in pcs]

    strong = [i for i, t in enumerate(onsets) if t % 2 == 0]
    targets: dict[int, int] = {}
    prev = min(tones(0), key=lambda d: (abs(d - (lo + hi) // 2), d))
    for i in strong:
        bar = int(onsets[i] // BEATS_PER_BAR)
        if i == strong[0]:
            targets[i] = prev
            continue
        last = i == strong[-1]
        aim = prev + rng.choice((2, 3, 4, -2) if bar == 0 else (-2, -3, -1, 2))
        prev = min(tones(bar, 2 if last else None), key=lambda d, a=aim: (abs(d - a), d))
        targets[i] = prev

    degrees = []
    current = targets[strong[0]]
    direction = 1
    for i in range(len(onsets)):
        if i in targets:
            current = targets[i]
        else:  # step toward the next target; once there, keep going (a turn, not a trill)
            goal = targets[min(j for j in strong if j > i)]
            direction = (goal > current) - (goal < current) or direction
            size = 1 if abs(goal - current) <= 2 else rng.choice((1, 2))
            if not lo <= current + direction * size <= hi:
                direction = -direction
            current += direction * size
        degrees.append(current)
    ends = onsets[1:] + [7.75]
    return [(t, round((e - t) * 0.9, 3), from_degree(d, key))
            for t, e, d in zip(onsets, ends, degrees)]


def snap_up(pitch: int, key: Key) -> int:
    scale = set(key.scale())
    while pitch % 12 not in scale:
        pitch += 1
    return pitch


def snap_down(pitch: int, key: Key) -> int:
    scale = set(key.scale())
    while pitch % 12 not in scale:
        pitch -= 1
    return pitch


def _transpose(motif: list[tuple[float, float, int]], degrees: int, key: Key, low: int,
               high: int) -> list[tuple[float, float, int]]:
    return [(s, d, _fold(from_degree(to_degree(p, key) + degrees, key), low, high))
            for s, d, p in motif]


def _retrograde(motif: list[tuple[float, float, int]]) -> list[tuple[float, float, int]]:
    """The pitches backwards over the original rhythm."""
    pitches = [p for _, _, p in motif][::-1]
    return [(s, d, p) for (s, d, _), p in zip(motif, pitches)]


def _nearest_tone(pitch: int, pcs: list[int], low: int, high: int) -> int:
    for offset in range(12):
        for candidate in (pitch - offset, pitch + offset):
            if low <= candidate <= high and candidate % 12 in pcs:
                return candidate
    return pitch


@dataclass
class Melody:
    """Plays a motif across sections: original and a degree-shifted answer in A sections,
    retrograde (then shifted) in contrast sections. The song's first statement is the original.
    Notes starting on `strong` beats of a bar are moved to the nearest tone of that bar's chord."""

    motif: list[tuple[float, float, int]]
    strong: tuple[float, ...]
    shift: int
    window: tuple[int, int]
    played: int = 0

    def _variant(self, index: int, contrast: bool, key: Key) -> list[tuple[float, float, int]]:
        low, high = self.window
        if self.played == 0:
            return self.motif
        base = _retrograde(self.motif) if contrast else self.motif
        return base if index % 2 == 0 else _transpose(base, self.shift, key, low, high)

    def notes(self, span: Span, ctx: Context) -> list[Note]:
        low, high = self.window
        length = motif_bars(self.motif)
        dense = span.section.energy >= 0.7
        contrast = span.section.name in CONTRAST_SECTIONS
        notes = []
        index = 0
        for slot, bar0 in enumerate(range(0, span.section.bars, length)):
            if not dense and slot % 2 == 1:
                continue  # calmer sections leave room: motif, rest, motif, rest
            phrase = self._variant(index, contrast, ctx.key)
            index += 1
            self.played += 1
            for start, dur, pitch in phrase:
                t = bar0 * BEATS_PER_BAR + start
                if t >= span.beats:
                    break
                bar, within = divmod(t, BEATS_PER_BAR)
                roman = span.roman(int(bar))
                if within in self.strong:
                    pitch = _nearest_tone(pitch, chord_tones(roman, ctx.key), low, high)
                vel = (0.8 if within == 0 else 0.7) * _energy_gain(span)
                notes.append(Note(
                    round(span.start + bar * BEATS_PER_BAR + swing_offset(within, ctx.genre.swing),
                          4),
                    round(min(dur, span.beats - t), 4), pitch, _velocity(vel),
                    chord_tone=pitch % 12 in chord(roman, ctx.key)))
        return notes


# --- texture and effects -----------------------------------------------------------------

def texture_notes(role: str, span: Span) -> list[Note]:
    """Texture: one held note per section. FX: a riser over the last 2 bars before a lift."""
    if role == "texture":
        return [Note(span.start, span.beats, 60, 0.6)]
    lift = span.next_energy is not None and span.next_energy > span.section.energy + 0.2
    if role == "fx" and lift and span.section.bars >= 2:
        return [Note(span.start + span.beats - 2 * BEATS_PER_BAR, 2 * BEATS_PER_BAR, 60, 0.7)]
    return []
