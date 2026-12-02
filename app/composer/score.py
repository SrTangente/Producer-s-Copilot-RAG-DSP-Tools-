"""SongPlan (what Claude decides), Score (concrete notes) and their validators."""

from dataclasses import dataclass, field, replace
from typing import Any, Literal

from app.composer.brief import SongBrief
from app.composer.genres import GENRES, TrackSpec
from app.composer.theory import NOTE_NAMES, Key, chord, snap_to_scale, split_roman
from app.dsp.preset_names import PRESET_NAMES

BEATS_PER_BAR = 4
AUTOMATION_PARAMS = ("cutoff", "gain", "reverb_send")
ROLE_RANGES: dict[str, tuple[int, int]] = {
    "bass": (28, 55), "pad": (48, 84), "lead": (60, 96), "pluck": (55, 91), "keys": (48, 88)}
_UNTONAL_ROLES = ("kick", "snare", "clap", "hat_closed", "hat_open", "fx", "texture")
_ROLE_GROUPS = (("bass", "pad", "lead", "pluck", "keys"),
                ("kick", "snare", "clap", "hat_closed", "hat_open"), ("fx", "texture"))


@dataclass
class SectionPlan:
    """A song section: one chord per bar (cycled if fewer), energy 0-1, active track ids."""

    name: str
    bars: int
    energy: float
    chords: list[str]
    tracks: list[str]


@dataclass
class Automation:
    """A normalized (0-1) parameter ramp over one section."""

    track: str
    param: Literal["cutoff", "gain", "reverb_send"]
    section: str
    start: float
    end: float


@dataclass
class Reason:
    """Why a decision was taken; sources are knowledge-base fragment ids."""

    decision: str
    sources: list[str]


@dataclass
class SongPlan:
    """Structure, harmony, instrumentation and automation. Claude writes no notes."""

    sections: list[SectionPlan]
    tracks: list[TrackSpec]
    motif: list[tuple[float, float, int]] | None
    automations: list[Automation]
    reasons: list[Reason]

    def to_dict(self) -> dict[str, Any]:
        """Dict with exactly the keys of SONG_PLAN_SCHEMA (no motif is an empty list)."""
        return {
            "sections": [{"name": s.name, "bars": s.bars, "energy": s.energy,
                          "chords": list(s.chords), "tracks": list(s.tracks)}
                         for s in self.sections],
            "tracks": [{"id": t.id, "role": t.role, "preset": t.preset, "pan": t.pan,
                        "gain_db": t.gain_db} for t in self.tracks],
            "motif": [list(n) for n in self.motif or []],
            "automations": [{"track": a.track, "param": a.param, "section": a.section,
                             "start": a.start, "end": a.end} for a in self.automations],
            "reasons": [{"decision": r.decision, "sources": list(r.sources)}
                        for r in self.reasons],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SongPlan":
        """Parse what SONG_PLAN_SCHEMA describes."""
        motif = [(float(s), float(du), int(p)) for s, du, p in d.get("motif") or []]
        return cls(
            sections=[SectionPlan(s["name"], int(s["bars"]), float(s["energy"]),
                                  list(s["chords"]), list(s["tracks"]))
                      for s in d.get("sections", [])],
            tracks=[TrackSpec(t["id"], t["role"], t["preset"], float(t["pan"]),
                              float(t["gain_db"])) for t in d.get("tracks", [])],
            motif=motif or None,
            automations=[Automation(a["track"], a["param"], a["section"], float(a["start"]),
                                    float(a["end"])) for a in d.get("automations", [])],
            reasons=[Reason(r["decision"], list(r["sources"])) for r in d.get("reasons", [])])


def _obj(properties: dict[str, Any], description: str = "") -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": properties,
                              "required": list(properties), "additionalProperties": False}
    if description:
        schema["description"] = description
    return schema


def _array(items: dict[str, Any], description: str = "") -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "array", "items": items}
    if description:
        schema["description"] = description
    return schema


_STR = {"type": "string"}
_NUM = {"type": "number"}

SONG_PLAN_SCHEMA: dict[str, Any] = _obj({
    "sections": _array(_obj({
        "name": _STR,
        "bars": {"type": "integer", "description": "Number of bars, at least 1."},
        "energy": {"type": "number", "description": "0 (calm) to 1 (full)."},
        "chords": _array(_STR, "One roman numeral per bar, e.g. i, VI, V7, IVmaj7."),
        "tracks": _array(_STR, "Ids of the tracks playing in this section."),
    })),
    "tracks": _array(_obj({
        "id": _STR, "role": _STR, "preset": {"type": "string", "enum": list(PRESET_NAMES)},
        "pan": {"type": "number", "description": "-1 (left) to 1 (right)."},
        "gain_db": _NUM,
    })),
    "motif": _array(_array(_NUM), "Notes as [start_beat, duration_beats, midi_pitch]; "
                    "empty for no motif."),
    "automations": _array(_obj({
        "track": _STR, "param": {"type": "string", "enum": list(AUTOMATION_PARAMS)},
        "section": _STR, "start": {"type": "number", "description": "0 to 1."},
        "end": {"type": "number", "description": "0 to 1."},
    })),
    "reasons": _array(_obj({
        "decision": _STR, "sources": _array(_STR, "Knowledge-base fragment ids."),
    })),
})


@dataclass
class Note:
    """A note in beats; chord_tone marks notes that belong to the current chord."""

    start: float
    dur: float
    pitch: int
    vel: float
    chord_tone: bool = False


@dataclass
class ScoreTrack:
    """A track spec with its notes."""

    spec: TrackSpec
    notes: list[Note] = field(default_factory=list)


@dataclass
class Score:
    """The full composition: sections, notes per track, automation, rationale.

    ``genre`` (a ``GENRES`` id, or None when unknown) tells the renderer which
    loudness target and effects the song wants.
    """

    bpm: float
    key: Key
    sections: list[SectionPlan]
    tracks: list[ScoreTrack]
    automations: list[Automation]
    reasons: list[Reason]
    total_beats: float
    genre: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dict; the key becomes a string like "A minor"."""
        plan = SongPlan(self.sections, [t.spec for t in self.tracks], None,
                        self.automations, self.reasons).to_dict()
        return {
            "genre": self.genre,
            "bpm": self.bpm, "key": f"{NOTE_NAMES[self.key.tonic]} {self.key.mode}",
            "total_beats": self.total_beats, "sections": plan["sections"],
            "tracks": [{**spec, "notes": [
                {"start": n.start, "dur": n.dur, "pitch": n.pitch, "vel": n.vel,
                 "chord_tone": n.chord_tone} for n in t.notes]}
                for spec, t in zip(plan["tracks"], self.tracks)],
            "automations": plan["automations"], "reasons": plan["reasons"],
        }


def _is_valid_roman(roman: str, key: Key) -> bool:
    try:
        chord(roman, key)
    except ValueError:
        return False
    return True


def _replacement_preset(spec: TrackSpec, brief: SongBrief) -> str:
    defaults = GENRES[brief.genre].default_tracks
    for track in defaults:
        if track.role == spec.role:
            return track.preset
    for group in _ROLE_GROUPS:
        if spec.role in group:
            for track in defaults:
                if track.role in group:
                    return track.preset
    return defaults[0].preset


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))


def validate_plan(plan: SongPlan, brief: SongBrief) -> tuple[SongPlan, list[str]]:
    """Return a corrected copy of the plan and a human-readable list of corrections."""
    fixes: list[str] = []
    fallback = GENRES[brief.genre].progressions_for(brief.key.mode)[0]
    track_ids = {t.id for t in plan.tracks}

    sections = []
    for sec in plan.sections:
        bars, energy = sec.bars, sec.energy
        if bars < 1:
            fixes.append(f"section {sec.name!r}: bars {bars} -> 1")
            bars = 1
        if not 0.0 <= energy <= 1.0:
            fixes.append(f"section {sec.name!r}: energy {energy} clamped to {_clamp01(energy)}")
            energy = _clamp01(energy)
        chords = []
        for i, roman in enumerate(sec.chords):
            if _is_valid_roman(roman, brief.key):
                chords.append(roman)
            else:
                new = fallback[i % len(fallback)]
                fixes.append(f"section {sec.name!r}: chord {roman!r} at bar {i + 1} -> {new!r}")
                chords.append(new)
        tracks = []
        for tid in sec.tracks:
            if tid in track_ids:
                tracks.append(tid)
            else:
                fixes.append(f"section {sec.name!r}: unknown track {tid!r} dropped")
        sections.append(SectionPlan(sec.name, bars, energy, chords, tracks))

    specs = []
    for spec in plan.tracks:
        if spec.preset in PRESET_NAMES:
            specs.append(spec)
        else:
            preset = _replacement_preset(spec, brief)
            fixes.append(f"track {spec.id!r}: unknown preset {spec.preset!r} -> {preset!r}")
            specs.append(replace(spec, preset=preset))

    section_names = {s.name for s in plan.sections}
    automations = []
    for auto in plan.automations:
        label = f"automation {auto.param} on {auto.track!r}/{auto.section!r}"
        if auto.track not in track_ids or auto.section not in section_names:
            fixes.append(f"{label}: unknown track or section, dropped")
        elif auto.param not in AUTOMATION_PARAMS:
            fixes.append(f"{label}: unknown parameter, dropped")
        else:
            start, end = _clamp01(auto.start), _clamp01(auto.end)
            if (start, end) != (auto.start, auto.end):
                fixes.append(f"{label}: values clamped to [0, 1]")
            automations.append(replace(auto, start=start, end=end))

    fixed = SongPlan(sections, specs, plan.motif, automations, list(plan.reasons))
    return fixed, fixes


def _section_chord(score: Score, beat: float) -> str | None:
    """The chord numeral sounding at a beat, assuming sections run back to back in 4/4."""
    start = 0.0
    for sec in score.sections:
        end = start + sec.bars * BEATS_PER_BAR
        if beat < end and sec.chords:
            bar = int((beat - start) // BEATS_PER_BAR)
            return sec.chords[bar % len(sec.chords)]
        start = end
    return None


def _has_suffix(roman: str | None) -> bool:
    if not roman:
        return False
    try:
        return bool(split_roman(roman)[1])
    except ValueError:
        return False


def validate_score(score: Score) -> tuple[Score, list[str]]:
    """Return a corrected copy of the score: notes in time, in key and in range."""
    fixes: list[str] = []
    tracks = []
    for track in score.tracks:
        role = track.spec.role
        tonal = role not in _UNTONAL_ROLES
        bounds = ROLE_RANGES.get(role)
        notes = []
        for note in track.notes:
            label = f"track {track.spec.id!r} note at beat {note.start}"
            if not 0 <= note.start < score.total_beats:
                fixes.append(f"{label}: outside the song, dropped")
                continue
            pitch = note.pitch
            keep_chromatic = note.chord_tone and _has_suffix(_section_chord(score, note.start))
            if tonal and not keep_chromatic:
                snapped = snap_to_scale(pitch, score.key)
                if snapped != pitch:
                    fixes.append(f"{label}: pitch {pitch} out of key -> {snapped}")
                    pitch = snapped
            if bounds:
                lo, hi = bounds
                moved = pitch
                while moved < lo:
                    moved += 12
                while moved > hi:
                    moved -= 12
                if moved != pitch:
                    fixes.append(f"{label}: pitch {pitch} out of range -> {moved}")
                    pitch = moved
            notes.append(replace(note, pitch=pitch))
        tracks.append(ScoreTrack(track.spec, notes))
    fixed = replace(score, tracks=tracks)
    return fixed, fixes
