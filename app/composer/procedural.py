"""Procedural composer: plan a song from a brief, and expand any SongPlan into notes."""

import random
from dataclasses import replace
from typing import Any

from app.composer.brief import SongBrief
from app.composer.genres import GENRES, Genre, TrackSpec
from app.composer.parts import (CHORD_ROLES, CONTRAST_SECTIONS, DRUM_PITCHES, ENDING,
                                MELODIC_ROLES, Context, Span, texture_notes)
from app.composer.parts_melody import (Melody, Voicer, arpeggio_notes, generate_motif,
                                       prepare_motif)
from app.composer.parts_rhythm import bass_notes, drum_notes
from app.composer.score import (BEATS_PER_BAR, ROLE_RANGES, Automation, Note, Reason, Score,
                                ScoreTrack, SectionPlan, SongPlan)
from app.composer.theory import NOTE_NAMES, Key, chord, split_roman
from app.dsp.presets import PRESET_META

# Structural energy of each section name, before the brief's energy scales it.
_BASE_ENERGY = {"intro": 0.3, "outro": 0.3, "break": 0.4, "bridge": 0.45, "develop": 0.5,
                "build": 0.6, "verse": 0.6, "a": 0.6, "b": 0.8, "peak": 0.85, "chorus": 0.9,
                "hook": 0.95, "drop": 1.0}
_FADE_OUT_GENRES = ("lofi", "ambient", "synthwave")
_OUTRO_LEVEL = 0.85  # gain automation the fade-out outros end on: about -6 dB (0-1 spans -40..0 dB)
_MIN_SCALE, _MAX_SCALE = 0.5, 1.6  # how far a form may be stretched before it is restructured
_MOTIF_PRESETS = {"lofi": "ks_guitar", "ambient": "fm_bell"}
_EIGHT_BAR_GRID = ("house", "trap", "dnb", "synthwave")  # intros of 8+ bars stay on 8s
_PLUCK_UNDER_LEAD = (55, 74)
# The ending: a downbeat kick and open-hat crash under every sustaining part.
_ENDING_ROLES = ("kick", "hat_open", "bass", "pad", "keys", "lead", "pluck", "texture")


def target_bars(duration_s: float, bpm: float) -> int:
    """Whole bars closest to the requested duration."""
    return max(1, round(duration_s * bpm / (60 * BEATS_PER_BAR)))


def _bars(sections: list[SectionPlan]) -> int:
    return sum(s.bars for s in sections)


def _settle(sections: list[SectionPlan], target: int, intro_step: int | None) -> None:
    """Add or remove 4-bar phrases (intro: `intro_step` bars) until the song is `target` bars
    long; any remainder (never left when everything is on the 4-bar grid) is whole bars."""
    diff = target - _bars(sections)
    body = range(0 if intro_step is None else 1, len(sections))
    by_energy = sorted(body, key=lambda i: (-sections[i].energy, i)) or [0]
    turn = 0
    while abs(diff) >= 4:
        if diff > 0:  # grow the most energetic sections
            sections[by_energy[turn % len(by_energy)]].bars += 4
            diff -= 4
            turn += 1
            continue
        shrinkable = [i for i in body if sections[i].bars > 4]
        if shrinkable:
            sections[max(shrinkable, key=lambda i: (sections[i].bars, -i))].bars -= 4
            diff += 4
        elif intro_step is not None and sections[0].bars > intro_step:
            sections[0].bars -= intro_step
            diff += intro_step
        else:
            break
    if diff > 0:
        sections[-1].bars += diff
    for i in [len(sections) - 1, 0] + list(range(1, len(sections) - 1)):
        take = min(-diff, sections[i].bars - 1)
        if take > 0:
            sections[i].bars -= take
            diff += take


def fit_sections(sections: list[SectionPlan], target: int,
                 eight_bar_intro: bool = False) -> list[SectionPlan]:
    """Fit a form to `target` bars: keep it if resizing by 0.5-1.6x is enough, otherwise
    repeat the central sections or drop sections after the peak; when even that can't fit
    on the grid, keep the intro and the peak alone (with the outro if it fits, the ending
    closes the song otherwise). Then resize every section to a multiple of 4 bars (the intro
    to a multiple of 8 with `eight_bar_intro`). Returns copies."""
    if not sections or _bars(sections) == target:
        return [replace(s) for s in sections]
    if len(sections) >= 3:
        head, core, tail = sections[:1], sections[1:-1], sections[-1:]
    else:
        head, core, tail = [], list(sections), []
    peak = max(range(len(core)), key=lambda i: (core[i].energy, -i))
    # Dropping sections never removes the peak nor ends the body on a lull (e.g. a break).
    candidates = [core[:n] for n in range(len(core), peak, -1)
                  if n == len(core) or core[n - 1].energy >= core[0].energy]
    candidates += [core + core[-2:] * k for k in range(1, 4)]
    shapes = [(c, tail) for c in candidates] + [([core[peak]], tail), ([core[peak]], [])]

    intro_step = (8 if eight_bar_intro else 4) if head else None

    def cost(shape: tuple[list[SectionPlan], list[SectionPlan]]) -> tuple[bool, bool, int, int]:
        middle, end = shape
        total = _bars(head + middle + end)
        shortest = 4 * len(middle + end) + (intro_step or 0)  # every section on the grid
        resizable = _MIN_SCALE <= target / total <= _MAX_SCALE
        dropped = abs(len(middle) - len(core)) + len(tail) - len(end)
        return shortest > target, not resizable, dropped, abs(total - target)

    middle, end = min(shapes, key=cost)  # the least-changed form that resizes gracefully
    fitted = [replace(s) for s in head + middle + end]
    factor = target / _bars(fitted)
    for i, sec in enumerate(fitted):
        step = intro_step if i == 0 and intro_step else 4
        sec.bars = max(step, step * round(sec.bars * factor / step))
    _settle(fitted, target, intro_step)
    return fitted


def _tonic(sections: list[SectionPlan], key: Key) -> str:
    """The song's own tonic chord (e.g. i7 in lofi), or a plain i / I."""
    for sec in reversed(sections):
        for roman in sec.chords:
            if split_roman(roman)[0] in ("i", "I"):
                return roman
    return "i" if key.mode == "minor" else "I"


def arrange(sections: list[SectionPlan], tracks: list[TrackSpec], genre: Genre, key: Key,
            target: int) -> list[SectionPlan]:
    """Fit the body to the 4-bar grid and close on an ending of 1-4 bars of held tonic,
    so the song is exactly `target` bars. Idempotent: an arranged plan comes back unchanged."""
    body = [s for s in sections if s.name != ENDING]
    if not body:
        return []
    tail = (target % 4 or 4) if target > 8 else 0
    eight = genre.id in _EIGHT_BAR_GRID and len(body) >= 3 and body[0].bars >= 8
    body = fit_sections(body, target - tail, eight)
    if tail:  # the parts still playing hold the chord; drums give a last downbeat hit
        last = set(body[-1].tracks)
        playing = [t.id for t in tracks if t.role in ("kick", "hat_open")
                   or (t.role in _ENDING_ROLES and t.id in last)]
        body.append(SectionPlan(ENDING, tail, body[-1].energy, [_tonic(body, key)], playing))
    return body


# --- planning ----------------------------------------------------------------------------

def _bar_chords(progression: list[str], genre: Genre) -> list[str]:
    """Ambient moves one chord every two bars; the rest one chord per bar."""
    return [c for c in progression for _ in range(2)] if genre.id == "ambient" else list(progression)


def _pick_progression(options: list[list[str]], motif, brief: SongBrief,
                      rng: random.Random) -> list[str]:
    """Random, or, with a melody, one whose chords hold the melody's downbeats."""
    if not motif:
        return rng.choice(options)

    def fit(chords: list[str]) -> int:
        return sum(p % 12 in chord(chords[int(s // BEATS_PER_BAR) % len(chords)], brief.key)
                   for s, _, p in motif if s % BEATS_PER_BAR == 0)

    best = max(fit(c) for c in options)
    return rng.choice([c for c in options if fit(c) == best])


def _note(brief: SongBrief, text: str) -> None:
    if text not in brief.notes:  # planning the same brief twice adds it once
        brief.notes.append(text)


def _pick_tracks(genre: Genre, brief: SongBrief) -> list[TrackSpec]:
    """The genre's tracks as brief.instruments asks for them.

    Each entry is a track id or role of the genre (only those tracks play) or a preset name,
    as Claude's reading of the request gives (the preset plays its role: it replaces the
    preset of the track with that role, or adds that role's track, keeping the rest). The
    first preset named for a role wins. A drum preset for a part the genre does not have
    (no pattern would play it) and any other entry are ignored with a note in the brief.
    """
    defaults = genre.default_tracks
    presets: dict[str, str] = {}
    selected: set[str] = set()
    for name in brief.instruments:
        if name in PRESET_META:
            role = PRESET_META[name].role_hint
            if role in DRUM_PITCHES and all(t.role != role for t in defaults):
                _note(brief, f"instrument {name!r} ignored: {genre.id} has no {role} part")
            else:
                presets.setdefault(role, name)
        elif any(name in (t.id, t.role) for t in defaults):
            selected.add(name)
        else:
            _note(brief, f"instrument {name[:40]!r} ignored: not a preset or one of the "
                         f"{genre.id} tracks")
    tracks = [t for t in defaults if t.id in selected or t.role in selected] or list(defaults)
    for role, preset in presets.items():
        index = next((i for i, t in enumerate(tracks) if t.role == role), None)
        if index is not None:
            tracks[index] = replace(tracks[index], preset=preset)
        else:
            base = next((t for t in defaults if t.role == role), TrackSpec(role, role, preset))
            tracks.append(replace(base, preset=preset))
    needs_melody = brief.motif or genre.id != "ambient"  # ambient sings with its bells
    if needs_melody and not any(t.role in MELODIC_ROLES for t in tracks):
        tracks.append(TrackSpec("lead", "lead", _MOTIF_PRESETS.get(genre.id, "square_lead"),
                                pan=0.1, gain_db=-3.0))
    return tracks


def _section_tracks(name: str, base: float, tracks: list[TrackSpec], genre: Genre,
                    brief: SongBrief) -> list[str]:
    """Which tracks play: the genre's drum pattern decides drums, energy decides the rest."""
    patterns = genre.drum_patterns
    pattern = patterns.get(name, patterns.get("default", {}))
    shift = (brief.energy - 0.5) * 0.2  # energetic briefs bring parts in earlier
    has_pad = any(t.role == "pad" for t in tracks)
    active = []
    for track in tracks:
        role = track.role
        if role in DRUM_PITCHES:
            playing = bool(pattern.get(role))
        elif role == "bass":
            playing = base >= 0.5 - shift
        elif role in MELODIC_ROLES:
            playing = base >= (0.55 if brief.motif else 0.6) - shift
        elif role == "keys":
            playing = not has_pad or base >= 0.4 - shift
        else:
            playing = True
        if playing:
            active.append(track.id)
    return active


def _automations(sections: list[SectionPlan], tracks: list[TrackSpec], genre: Genre,
                 brightness: float) -> list[Automation]:
    roles = {t.id: t.role for t in tracks}
    tonal = ("pad", "keys", "lead", "pluck")
    autos: list[Automation] = []
    seen: set[str] = set()
    for index, sec in enumerate(sections):
        if sec.name in seen:
            continue
        seen.add(sec.name)
        ids = [t for t in sec.tracks if roles.get(t) in tonal]
        chords = [t for t in ids if roles[t] in CHORD_ROLES][:1]
        if sec.name == "intro":
            autos += [Automation(t, "cutoff", sec.name, round(0.2 + 0.2 * brightness, 2),
                                 round(0.5 + 0.4 * brightness, 2)) for t in chords]
        elif sec.name == "build":
            autos += [Automation(t, "cutoff", sec.name, 0.2, round(0.6 + 0.4 * brightness, 2))
                      for t in ids]
        elif sec.name in ("break", "bridge"):
            autos += [Automation(t, "reverb_send", sec.name, 0.3, round(0.6 + 0.2 * brightness, 2))
                      for t in ids]
        elif sec.name == "outro" and genre.id in _FADE_OUT_GENRES:
            autos += [Automation(t, "gain", sec.name, 1.0, _OUTRO_LEVEL) for t in sec.tracks]
        elif sec.name == "outro":
            autos += [Automation(t, "cutoff", sec.name, round(0.5 + 0.4 * brightness, 2), 0.2)
                      for t in chords]
        elif sec.name == ENDING:  # the held tonic dies away, from where the outro left it
            before = sections[index - 1].name if index else ""
            level = _OUTRO_LEVEL if before == "outro" and genre.id in _FADE_OUT_GENRES else 1.0
            autos += [Automation(t, "gain", sec.name, level, 0.0) for t in sec.tracks]
    return autos


def _sources(kb: Any, genre: str, topic: str) -> list[str]:
    if kb is None:
        return []
    return [chunk.id for chunk, _ in kb.search(f"{genre} {topic}", k=1, genre=genre)]


def plan_procedural(brief: SongBrief, kb: Any = None) -> SongPlan:
    """Choose form, harmony, tracks, motif and automation with Random(brief.seed)."""
    rng = random.Random(brief.seed)
    genre = GENRES[brief.genre]
    key_name = f"{NOTE_NAMES[brief.key.tonic]} {brief.key.mode}"
    form = rng.choice(genre.forms)
    options = [_bar_chords(p, genre) for p in genre.progressions_for(brief.key.mode)]
    motif = prepare_motif(brief.motif, brief.key, *ROLE_RANGES["lead"]) if brief.motif else None
    main = _pick_progression(options, motif, brief, rng)
    contrast = rng.choice([p for p in options if p != main] or [main])
    tracks = _pick_tracks(genre, brief)
    scale = 0.7 + 0.6 * brief.energy

    sections = []
    for name, bars in form:
        base = _BASE_ENERGY.get(name, 0.6)
        sections.append(SectionPlan(
            name, bars, round(min(1.0, base * scale), 2),
            list(contrast if name in CONTRAST_SECTIONS else main),
            _section_tracks(name, base, tracks, genre, brief)))
    sections = arrange(sections, tracks, genre, brief.key,
                       target_bars(brief.duration_s, brief.bpm))

    melodic = any(t.role in MELODIC_ROLES for t in tracks)
    if motif is None and melodic:
        low = 60 + round(5 * brief.brightness)
        motif = generate_motif(brief.key, main[:2], (low, low + 19), brief.energy, rng)

    def reason(text: str, topic: str) -> Reason:
        return Reason(text, _sources(kb, genre.id, topic))

    seconds = _bars(sections) * BEATS_PER_BAR * 60 / brief.bpm
    peak = max(sections, key=lambda s: s.energy)
    calm = sorted({s.name for s in sections
                   if len(s.tracks) < len(peak.tracks) and s.name != ENDING})
    reasons = [
        reason(f"Form {', '.join(f'{s.name} {s.bars}' for s in sections)}: "
               f"{_bars(sections)} bars, {seconds:.0f} s at {brief.bpm:g} BPM, fitted to "
               f"{brief.duration_s} s on a 4-bar grid, closing on a held tonic.",
               "song structure"),
        reason(f"Harmony in {key_name}: {'-'.join(main)}; contrast sections use "
               f"{'-'.join(contrast)} for lift"
               f"{' (chosen to fit the melody downbeats)' if brief.motif else ''}.",
               "chord progression"),
        reason(f"Tracks {', '.join(t.id for t in tracks)}; {', '.join(calm) or 'no section'} "
               f"thin out, {peak.name} has everything.", "arrangement"),
        reason(f"{genre.name} drum groove with swing {genre.swing:g}, ±10 % velocity and a fill "
               f"before each section change; bass on chord roots"
               f"{', an octave down (808)' if genre.id == 'trap' else ''}.", "drum groove"),
        reason("Automation: filter opens over the intro and build, reverb widens the break, "
               f"{'fade' if genre.id in _FADE_OUT_GENRES else 'filter closes'} in the outro, "
               "the final chord dies away.",
               "automation"),
    ]
    if melodic:
        origin = (f"your melody, snapped to {key_name}" if brief.motif
                  else "a 2-bar scale walk with chord tones on strong beats")
        reasons.append(reason(f"Lead motif from {origin}; answered a degree higher or lower and "
                              "played backwards in contrast sections.", "melody motif"))
    return SongPlan(sections, tracks, motif, _automations(sections, tracks, genre,
                                                          brief.brightness), reasons)


# --- expansion ---------------------------------------------------------------------------

def _melody(plan: SongPlan, brief: SongBrief, spans: list[Span], ctx: Context,
            spec: TrackSpec) -> Melody:
    low, high = ROLE_RANGES[spec.role]
    raw = plan.motif or brief.motif
    if raw:
        motif = prepare_motif(raw, brief.key, low, high)
    else:
        first = next((s for s in spans if spec.id in s.section.tracks), spans[0])
        window = (max(low, 60) + round(5 * brief.brightness),
                  min(high, max(low, 60) + round(5 * brief.brightness) + 19))
        motif = generate_motif(brief.key, [first.roman(0), first.roman(1)], window,
                               brief.energy, ctx.rng)
    strong = (0.0,) if brief.motif else (0.0, 2.0)  # a sung melody keeps its own beat 3
    return Melody(motif, strong, ctx.rng.choice((2, 1, -1)), (low, high),
                  faithful=bool(brief.motif))


def _track_notes(spec: TrackSpec, spans: list[Span], ctx: Context, melody: Melody | None,
                 has_lead: bool) -> list[Note]:
    role = spec.role
    voicer = Voicer(role) if role in CHORD_ROLES else None
    notes: list[Note] = []
    for span in spans:
        if spec.id not in span.section.tracks:
            continue
        if role in DRUM_PITCHES:
            notes += drum_notes(role, span, ctx)
        elif role == "bass":
            notes += bass_notes(span, ctx)
        elif voicer is not None:
            notes += voicer.notes(span, ctx)
        elif role == "pluck" and has_lead:
            notes += arpeggio_notes(span, ctx, *_PLUCK_UNDER_LEAD)
        elif role in MELODIC_ROLES and melody is not None:
            notes += melody.notes(span, ctx)
        elif role in ("texture", "fx"):
            notes += texture_notes(role, span)
    return notes


def expand_plan(plan: SongPlan, brief: SongBrief) -> Score:
    """Turn a plan into notes, fitted to brief.duration_s, deterministic for brief.seed."""
    genre = GENRES[brief.genre]
    ctx = Context(brief.key, genre, brief.brightness, random.Random(brief.seed))
    fallback = genre.progressions_for(brief.key.mode)[0]
    sections = [replace(s, chords=list(s.chords) or list(fallback)) for s in plan.sections]
    sections = arrange(sections, plan.tracks, genre, brief.key,
                       target_bars(brief.duration_s, brief.bpm))

    roles = {t.id: t.role for t in plan.tracks}
    spans, start = [], 0.0
    for i, sec in enumerate(sections):
        nxt = sections[i + 1].energy if i + 1 < len(sections) else None
        spans.append(Span(sec, start, nxt, frozenset(roles[t] for t in sec.tracks if t in roles)))
        start += sec.bars * BEATS_PER_BAR

    has_lead = "lead" in roles.values()
    tracks = []
    for spec in plan.tracks:
        melodic = spec.role == "lead" or (spec.role == "pluck" and not has_lead)
        melody = _melody(plan, brief, spans, ctx, spec) if melodic and spans else None
        tracks.append(ScoreTrack(spec, _track_notes(spec, spans, ctx, melody, has_lead)))
    return Score(brief.bpm, brief.key, sections, tracks, list(plan.automations),
                 list(plan.reasons), start, genre=brief.genre)
