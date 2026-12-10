"""SongBrief: merge inputs (text, melody, reference, image) into one song brief."""

import math
import random
from dataclasses import dataclass, field
from typing import Any

from app.composer.genres import GENRES
from app.composer.theory import NOTE_NAMES, Key

SOURCES = ("text", "melody", "reference", "image", "default")
_PRIORITY = SOURCES[:4]  # highest first
MIN_DURATION_S, MAX_DURATION_S = 60, 180


@dataclass
class BriefPart:
    """Fields suggested by one input source.

    Besides the SongBrief fields, a part may carry `key_mode` ("major"/"minor"): a mode
    without a tonic, used only when no part supplies a full `key`.
    """

    fields: dict[str, Any]
    source: str

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"invalid source: {self.source!r}")


@dataclass
class SongBrief:
    """Everything the composer needs to start writing a song."""

    genre: str
    bpm: float
    key: Key
    mood: str
    energy: float
    brightness: float
    duration_s: int
    instruments: list[str]
    motif: list[tuple[float, float, int]] | None
    seed: int
    provenance: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dict; the key becomes a string like "F# minor"."""
        return {
            "genre": self.genre, "bpm": self.bpm,
            "key": f"{NOTE_NAMES[self.key.tonic]} {self.key.mode}",
            "mood": self.mood, "energy": self.energy, "brightness": self.brightness,
            "duration_s": self.duration_s, "instruments": list(self.instruments),
            "motif": None if self.motif is None else [list(n) for n in self.motif],
            "seed": self.seed, "provenance": dict(self.provenance),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SongBrief":
        """Inverse of to_dict."""
        motif = d.get("motif")
        return cls(
            genre=d["genre"], bpm=float(d["bpm"]), key=Key.parse(d["key"]), mood=d["mood"],
            energy=float(d["energy"]), brightness=float(d["brightness"]),
            duration_s=int(d["duration_s"]), instruments=list(d["instruments"]),
            motif=None if motif is None else [(float(s), float(n), int(m)) for s, n, m in motif],
            seed=int(d["seed"]), provenance=dict(d.get("provenance", {})),
            notes=list(d.get("notes", [])),
        )


def _candidates(parts: list[BriefPart], name: str) -> list[tuple[str, Any]]:
    """(source, value) for every part that has this field, best source first."""
    found = [(p.source, p.fields[name]) for p in parts
             if name in p.fields and p.fields[name] is not None and p.source in _PRIORITY]
    return sorted(found, key=lambda c: _PRIORITY.index(c[0]))


def _fold_tempo(bpm: float, lo: int, hi: int) -> float | None:
    """The tempo, doubled or halved into [lo, hi] if that makes it fit, else None."""
    for candidate in (bpm, bpm * 2, bpm / 2):
        if lo <= candidate <= hi:
            return candidate
    return None


def _clamp01(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number):
        return None
    return min(1.0, max(0.0, number))


def _as_instruments(value: Any) -> list[str] | None:
    if isinstance(value, (list, tuple)) and value and all(isinstance(i, str) for i in value):
        return list(value)
    return None


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _as_motif(value: Any) -> list[tuple[float, float, int]] | None:
    if not isinstance(value, (list, tuple)) or not value:
        return None
    motif = []
    for note in value:
        if not (isinstance(note, (list, tuple)) and len(note) == 3
                and all(_is_number(x) for x in note)):
            return None
        motif.append((float(note[0]), float(note[1]), int(note[2])))
    return motif


def _as_key(value: Any) -> Key | None:
    if isinstance(value, Key):
        return value
    try:
        return Key.parse(str(value))
    except ValueError:
        return None


def _key_from_mode(parts: list[BriefPart], tonic: int, provenance: dict[str, str],
                   notes: list[str]) -> Key | None:
    """A key with the best part's mode (major/minor) and the seeded tonic, if any part has one."""
    for source, raw in _candidates(parts, "key_mode"):
        mode = str(raw).lower()
        if mode in ("major", "minor"):
            provenance["key"] = source
            return Key(tonic, mode)
        notes.append(f"key_mode from {source} ignored: unusable value {raw!r}")
    return None


def merge_parts(parts: list[BriefPart], duration_s: int, seed: int) -> SongBrief:
    """Merge brief parts (text > melody > reference > image > default) into a SongBrief."""
    rng = random.Random(seed)
    notes: list[str] = []
    provenance: dict[str, str] = {}

    # Draw every default up front so the RNG stream does not depend on the inputs.
    default_genre = rng.choice(sorted(GENRES))
    draws = [rng.random() for _ in range(5)]
    default_tonic = rng.randrange(12)

    def pick(name: str, convert) -> Any:
        for source, raw in _candidates(parts, name):
            value = convert(raw)
            if value is not None:
                provenance[name] = source
                return value
            notes.append(f"{name} from {source} ignored: unusable value {raw!r}")
        provenance[name] = "default"
        return None

    genre_id = pick("genre", lambda g: str(g).lower() if str(g).lower() in GENRES else None)
    if genre_id is None:
        genre_id = default_genre
    genre = GENRES[genre_id]
    lo, hi = genre.bpm_range

    def tempo(raw: Any) -> float | None:
        try:
            return _fold_tempo(float(raw), lo, hi)
        except (TypeError, ValueError):
            return None

    bpm = pick("bpm", tempo)
    if bpm is None:
        bpm = float(lo + round(draws[0] * (hi - lo)))
    key = pick("key", _as_key)
    if key is None:
        key = _key_from_mode(parts, default_tonic, provenance, notes)
    if key is None:
        key = Key(default_tonic, genre.mode_bias)
    mood = pick("mood", lambda m: str(m) if str(m).strip() else None)
    if mood is None:
        mood = genre.moods[int(draws[1] * len(genre.moods))]
    energy = pick("energy", _clamp01)
    if energy is None:
        energy = round(0.3 + 0.6 * draws[2], 2)
    brightness = pick("brightness", _clamp01)
    if brightness is None:
        brightness = round(0.3 + 0.6 * draws[3], 2)
    instruments = pick("instruments", _as_instruments)
    if instruments is None:
        instruments = [t.id for t in genre.default_tracks]
    motif = pick("motif", _as_motif)

    return SongBrief(
        genre=genre_id, bpm=bpm, key=key, mood=mood, energy=energy, brightness=brightness,
        duration_s=min(MAX_DURATION_S, max(MIN_DURATION_S, int(duration_s))),
        instruments=instruments, motif=motif, seed=seed, provenance=provenance, notes=notes)
