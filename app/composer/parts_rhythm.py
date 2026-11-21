"""Rhythm section generators: drums and bass."""

from app.composer.parts import (DRUM_PITCHES, STEP, Context, Span, energy_gain, swing_offset,
                                velocity)
from app.composer.score import Note
from app.composer.theory import chord

_DRUM_VELOCITY = {"kick": 0.95, "snare": 0.9, "clap": 0.85, "hat_closed": 0.7, "hat_open": 0.65}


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
            (s * STEP, 0.5 + 0.5 * i / (len(roll) - 1)) for i, s in enumerate(roll)]
    if role == lead:  # hats only: a 16th run over the last beat
        return [h for h in hits if h[0] < 3] + [(s * STEP, 0.5 + 0.1 * i)
                                                for i, s in enumerate(range(12, 16))]
    lift = span.next_energy is not None and span.next_energy > span.section.energy + 0.25
    if role == "kick" and lift:
        return [h for h in hits if h[0] < 2]
    return hits


def _ending_hit(role: str, span: Span, ctx: Context) -> list[Note]:
    """The ending: one downbeat kick and an open hat ringing like a crash, nothing else."""
    if role not in ("kick", "hat_open"):
        return []
    vel = _DRUM_VELOCITY[role] * (1 + ctx.rng.uniform(-0.1, 0.1))
    return [Note(span.start, 2.0 if role == "hat_open" else STEP, DRUM_PITCHES[role],
                 velocity(vel))]


def drum_notes(role: str, span: Span, ctx: Context) -> list[Note]:
    """The genre's pattern for this section, swung, humanized, with a fill before a change."""
    if span.is_ending:
        return _ending_hit(role, span, ctx)
    patterns = ctx.genre.drum_patterns
    pattern = patterns.get(span.section.name, patterns.get("default", {}))
    steps = pattern.get(role, [])
    if not steps:
        return []
    free = [s for s in (7, 15, 3, 11, 6, 14) if s not in steps]
    ghosts = free[:2] if role == "hat_closed" else []  # busier hats when the energy is up
    base = _DRUM_VELOCITY[role] * energy_gain(span)
    notes = []
    for bar in range(span.section.bars):
        hits = [(s * STEP, _accent(role, s)) for s in steps]
        if span.section.energy >= 0.8:
            hits += [(s * STEP, 0.5) for s in ghosts]
        if bar == span.section.bars - 1 and span.next_energy is not None:
            hits = _fill(role, hits, span, pattern)
        elif ctx.genre.id == "trap" and role == "hat_closed" and bar % 4 == 3:
            hits = [h for h in hits if h[0] < 3] + [(3 + i / 6, 0.6 + 0.08 * i) for i in range(6)]
        for pos, accent in sorted(hits):
            vel = base * accent * (1 + ctx.rng.uniform(-0.1, 0.1))
            start = span.bar_start(bar) + swing_offset(pos, ctx.genre)
            dur = 0.5 if role == "hat_open" else STEP
            notes.append(Note(round(start, 4), dur, DRUM_PITCHES[role], velocity(vel)))
    return notes


def bass_notes(span: Span, ctx: Context) -> list[Note]:
    """Chord root on every step of the genre's bass pattern; 808s an octave down in trap.
    The ending holds the root."""
    pattern = sorted(ctx.genre.bass_pattern) or [0]
    if span.section.energy < 0.5 or span.is_ending:
        pattern = pattern[:1]  # calm sections: one long root per bar
    notes = []
    for bar in range(span.section.bars):
        root = chord(span.roman(bar), ctx.key)[0]
        pitch = 40 + (root - 40) % 12  # E2..D#3
        if ctx.genre.id == "trap":
            pitch -= 12  # E1..D#2, 808 register
        if span.is_ending:
            vel = velocity(0.8 * energy_gain(span))
            return [Note(span.start, span.beats, pitch, vel, chord_tone=True)]
        for i, step in enumerate(pattern):
            nxt = pattern[i + 1] if i + 1 < len(pattern) else 16
            note_pitch = pitch
            if ctx.genre.id == "synthwave" and i % 2 == 1 and pitch + 12 <= 55:
                note_pitch = pitch + 12  # octave-bouncing synthwave bass
            start = span.bar_start(bar) + swing_offset(step * STEP, ctx.genre)
            vel = (0.8 if i == 0 else 0.7) * energy_gain(span)
            notes.append(Note(round(start, 4), round(max(0.2, (nxt - step) * STEP * 0.9), 4),
                              note_pitch, velocity(vel), chord_tone=True))
    return notes
