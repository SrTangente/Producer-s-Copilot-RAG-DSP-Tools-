"""Harmony and melody generators: voice-led chords, arpeggios, motifs and the lead line."""

import math
import random
from dataclasses import dataclass

from app.composer.parts import (CONTRAST_SECTIONS, STEP, Context, Span, chord_tones, energy_gain,
                                swing_offset, velocity)
from app.composer.score import BEATS_PER_BAR, Note
from app.composer.theory import Key, chord, snap_to_scale, voice

Motif = list[tuple[float, float, int]]  # (start beat, duration, MIDI pitch)
MAX_MOTIF_BARS = 4

_OPENING_CELLS = {  # onsets (beats) of a motif's first bar, by energy
    "calm": ((0, 2, 3), (0, 1.5, 2, 3)),
    "mid": ((0, 1, 1.5, 2, 3), (0, 0.75, 1.5, 2, 3), (0, 0.5, 1, 2, 2.5, 3)),
    "busy": ((0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5), (0, 0.75, 1.5, 2, 2.75, 3.5)),
}
_CADENCE_CELLS = ((0, 1, 2), (0, 0.5, 1, 2), (0, 1.5, 2), (0, 0.75, 1.5, 2))  # ends on beat 3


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
        vel = velocity((0.45 if self.role == "pad" else 0.55) + 0.3 * span.section.energy)
        if span.is_ending:  # one held chord, strummed on lofi keys
            self.prev = lead_voices(chord_tones(span.roman(0), ctx.key), low, high, self.prev)
            strum = 0.03 if self.role == "keys" and ctx.genre.id == "lofi" else 0.0
            return [Note(round(span.start + strum * i, 4), span.beats - strum * i, p, vel,
                         chord_tone=True) for i, p in enumerate(self.prev)]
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
            return [Note(round(t0 + swing_offset(i / per_beat, ctx.genre), 4),
                         2.0 if i < count - 1 else 1.0, voicing[i % len(voicing)], vel,
                         chord_tone=True) for i in range(count)]
        if ctx.genre.id == "lofi":  # strummed Rhodes, a second hit on the "and" of 3
            hits = [(0.0, 2.5), (2.5, 1.5)] if span.section.energy >= 0.5 else [(0.0, 4.0)]
            strum = 0.03
        else:
            hits, strum = [(0.0, 1.5), (2.0, 1.5)], 0.0
        notes = []
        for pos, dur in hits:
            swung = swing_offset(pos, ctx.genre)
            length = dur - (swung - pos)  # a late hit ends on time
            notes += [Note(round(t0 + swung + strum * i, 4), round(length - strum * i, 4), p,
                           vel, chord_tone=True) for i, p in enumerate(voicing)]
        return notes


def arpeggio_notes(span: Span, ctx: Context, low: int, high: int) -> list[Note]:
    """8th-note arpeggio over each bar's chord (a pluck under a separate lead); the ending
    rolls the chord once and lets it ring."""
    notes = []
    vel = velocity(0.6 * energy_gain(span))
    for bar in range(span.section.bars):
        voicing = voice(chord_tones(span.roman(bar), ctx.key), low, high)
        if span.is_ending:
            return [Note(span.start + 0.25 * i, span.beats - 0.25 * i, p, vel, chord_tone=True)
                    for i, p in enumerate(voicing)]
        order = voicing + voicing[-2:0:-1]
        for i in range(8):
            start = span.bar_start(bar) + swing_offset(i * 0.5, ctx.genre)
            notes.append(Note(round(start, 4), 0.45, order[i % len(order)], vel, chord_tone=True))
    return notes


# --- scale degrees -----------------------------------------------------------------------

def _offsets(key: Key) -> list[int]:
    return [(p - key.tonic) % 12 for p in key.scale()]


def to_degree(pitch: int, key: Key) -> int:
    """Absolute scale degree of an in-scale pitch (7 per octave)."""
    octave, offset = divmod(pitch - key.tonic, 12)
    return octave * 7 + _offsets(key).index(offset)


def from_degree(degree: int, key: Key) -> int:
    octave, index = divmod(degree, 7)
    return key.tonic + 12 * octave + _offsets(key)[index]


def scale_step(pitch: int, key: Key, direction: int) -> int:
    """The pitch itself if in key, else the next in-key pitch in `direction` (+1 up, -1 down)."""
    scale = set(key.scale())
    while pitch % 12 not in scale:
        pitch += direction
    return pitch


def _fold(pitch: int, low: int, high: int) -> int:
    while pitch < low:
        pitch += 12
    while pitch > high:
        pitch -= 12
    return pitch


def _replacement(out: list[int], j: int, key: Key, window: tuple[int, int],
                 pcs: list[int] | None) -> int | None:
    """A new pitch for out[j] that breaks an a-b-a-b: a free note keeps moving the way the
    line was going; a strong-beat note moves to another tone of its chord."""
    low, high = window
    avoid = {out[j - 1], out[j - 2] if j >= 2 else out[j - 1]}
    if j + 1 < len(out):
        avoid.add(out[j + 1])
    if pcs is not None:
        near = sorted(range(low, high + 1), key=lambda p: (abs(p - out[j]), p))
        return next((p for p in near if p % 12 in pcs and p not in avoid | {out[j]}), None)
    anchor = out[j - 1]
    before = out[j - 2] if j >= 2 else anchor
    direction = (anchor > before) - (anchor < before) or 1
    degree = to_degree(snap_to_scale(anchor, key), key)
    for move in (direction, 2 * direction, -2 * direction):
        candidate = from_degree(degree + move, key)
        if low <= candidate <= high and candidate not in avoid | {out[j]}:
            return candidate
    return None


def untrill(pitches: list[int], key: Key, window: tuple[int, int], frozen: set[int],
            strong: dict[int, list[int]] | None = None) -> list[int]:
    """Never oscillate between the same two pitches more than twice in a row (a-b-a-b).
    `frozen` notes never change (already played); `strong` notes (index -> chord pitch
    classes) change only to another chord tone, and only when no free note can."""
    strong = strong or {}
    out = list(pitches)
    for i in range(3, len(out)):
        a, b, c, d = out[i - 3:i + 1]
        if a != c or b != d or a == b:
            continue
        movable = [k for k in (i, i - 1, i - 2) if k >= 1 and k not in frozen]
        for j in [k for k in movable if k not in strong] + [k for k in movable if k in strong]:
            candidate = _replacement(out, j, key, window, strong.get(j))
            if candidate is not None:
                out[j] = candidate
                break
    return out


# --- motifs ------------------------------------------------------------------------------

def prepare_motif(motif: Motif, key: Key, low: int, high: int) -> Motif:
    """Quantize to 16ths, start at 0, snap into the key, move by octaves into [low, high]."""
    notes: Motif = []
    t0 = min(s for s, _, _ in motif)
    for start, dur, pitch in sorted(motif):
        s = round((start - t0) / STEP) * STEP
        if s >= MAX_MOTIF_BARS * BEATS_PER_BAR or (notes and notes[-1][0] == s):
            continue
        notes.append((s, max(STEP, round(dur / STEP) * STEP), snap_to_scale(pitch, key)))
    shift = min((0, 12, -12, 24, -24, 36, -36),
                key=lambda k: sum(not low <= p + k <= high for _, _, p in notes))
    return [(s, d, _fold(p + shift, low, high)) for s, d, p in notes]


def motif_bars(motif: Motif) -> int:
    end = max(s + d for s, d, _ in motif)
    return max(1, min(MAX_MOTIF_BARS, math.ceil(end / BEATS_PER_BAR - 1e-9)))


def generate_motif(key: Key, romans: list[str], window: tuple[int, int], energy: float,
                   rng: random.Random) -> Motif:
    """A 2-bar scale walk: chord tones on beats 1 and 3, steps of a 2nd or 3rd between them,
    rising over the first bar and resolving to the chord's root or third at the end."""
    level = "calm" if energy < 0.4 else "mid" if energy < 0.7 else "busy"
    onsets = [float(t) for t in rng.choice(_OPENING_CELLS[level])]
    onsets += [4.0 + t for t in rng.choice(_CADENCE_CELLS)]
    lo = to_degree(scale_step(window[0], key, 1), key)
    hi = to_degree(scale_step(window[1], key, -1), key)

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
    pitches = untrill([from_degree(d, key) for d in degrees], key, window, set(strong))
    ends = onsets[1:] + [7.75]
    return [(t, round((e - t) * 0.9, 3), p) for t, e, p in zip(onsets, ends, pitches)]


def _trills(pitches: list[int]) -> bool:
    """Whether the line ends a-b-a-b."""
    return (len(pitches) >= 4 and pitches[-4] == pitches[-2] and pitches[-3] == pitches[-1]
            and pitches[-1] != pitches[-2])


def _transpose(motif: Motif, degrees: int, key: Key, low: int, high: int) -> Motif:
    return [(s, d, _fold(from_degree(to_degree(p, key) + degrees, key), low, high))
            for s, d, p in motif]


def _retrograde(motif: Motif) -> Motif:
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
    Notes starting on `strong` beats of a bar are moved to the nearest tone of that bar's chord;
    unless `faithful` (a sung melody), trills are broken up. The ending holds the root or third
    of the final chord nearest the last note played."""

    motif: Motif
    strong: tuple[float, ...]
    shift: int
    window: tuple[int, int]
    faithful: bool = False
    played: int = 0
    recent: tuple[int, ...] = ()  # the last pitches played, so trills can't span sections

    def _variant(self, index: int, contrast: bool, key: Key) -> Motif:
        low, high = self.window
        if self.played == 0:
            return self.motif
        base = _retrograde(self.motif) if contrast else self.motif
        return base if index % 2 == 0 else _transpose(base, self.shift, key, low, high)

    def _ending(self, span: Span, ctx: Context) -> list[Note]:
        low, high = self.window
        last = self.recent[-1] if self.recent else self.motif[0][2]
        options = [_nearest_tone(last, [pc], low, high)
                   for pc in chord_tones(span.roman(0), ctx.key)[:2]]
        options.sort(key=lambda p: abs(p - last))
        pitch = next((p for p in options if not _trills([*self.recent[-3:], p])), options[0])
        return [Note(span.start, span.beats, pitch, velocity(0.7 * energy_gain(span)),
                     chord_tone=True)]

    def notes(self, span: Span, ctx: Context) -> list[Note]:
        if span.is_ending:
            return self._ending(span, ctx)
        low, high = self.window
        length = motif_bars(self.motif)
        dense = span.section.energy >= 0.7
        contrast = span.section.name in CONTRAST_SECTIONS
        placed = []  # (beat in section, duration, pitch, strong)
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
                if within in self.strong:
                    pitch = _nearest_tone(pitch, chord_tones(span.roman(int(bar)), ctx.key),
                                          low, high)
                placed.append((t, min(dur, span.beats - t), pitch, within in self.strong))
        pitches = [p for _, _, p, _ in placed]
        if not self.faithful:
            history = list(self.recent[-3:])
            strong = {len(history) + i: chord_tones(span.roman(int(t // BEATS_PER_BAR)), ctx.key)
                      for i, (t, _, _, is_strong) in enumerate(placed) if is_strong}
            pitches = untrill(history + pitches, ctx.key, self.window,
                              set(range(len(history))), strong)[len(history):]
        notes = []
        onsets = [t for t, _, _, _ in placed] + [span.beats]
        for i, ((t, dur, _, _), pitch) in enumerate(zip(placed, pitches)):
            bar, within = divmod(t, BEATS_PER_BAR)
            vel = (0.8 if within == 0 else 0.7) * energy_gain(span)
            late = swing_offset(within, ctx.genre) - within
            length = min(dur, onsets[i + 1] - t) - late  # legato, and a late note ends on time
            notes.append(Note(round(span.start + t + late, 4), round(length, 4), pitch,
                              velocity(vel),
                              chord_tone=pitch % 12 in chord(span.roman(int(bar)), ctx.key)))
        self.recent = (*self.recent, *pitches)[-3:]
        return notes
