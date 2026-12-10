"""Text input: Spanish and English keywords, tempo numbers and written keys become a BriefPart."""

import re
import unicodedata

from app.composer.brief import BriefPart
from app.composer.theory import NOTE_NAMES

_MINOR = {"mode": "minor"}
_MAJOR = {"mode": "major"}

# Phrase (Spanish or English, any case or accents) -> fields. "mode" means key_mode.
KEYWORDS: dict[str, dict] = {
    # genres
    "lo-fi": {"genre": "lofi"}, "lofi": {"genre": "lofi"}, "lo fi": {"genre": "lofi"},
    "chillhop": {"genre": "lofi"}, "boom bap": {"genre": "lofi"},
    "house": {"genre": "house"}, "deep house": {"genre": "house"},
    "techno": {"genre": "house", "energy": 0.8}, "club": {"genre": "house"},
    "discoteca": {"genre": "house"},
    "synthwave": {"genre": "synthwave"}, "synth wave": {"genre": "synthwave"},
    "retrowave": {"genre": "synthwave"}, "outrun": {"genre": "synthwave"},
    "ochentero": {"genre": "synthwave"}, "80s": {"genre": "synthwave"},
    "ambient": {"genre": "ambient"}, "ambiental": {"genre": "ambient"},
    "ambiente": {"genre": "ambient"}, "drone": {"genre": "ambient"},
    "trap": {"genre": "trap"}, "808": {"genre": "trap"},
    "dnb": {"genre": "dnb"}, "drum and bass": {"genre": "dnb"},
    "drum n bass": {"genre": "dnb"}, "drum & bass": {"genre": "dnb"},
    "jungle": {"genre": "dnb"}, "liquid": {"genre": "dnb"},
    # moods (sad is the one mood the genres do not list)
    "triste": {"mood": "sad", **_MINOR}, "sad": {"mood": "sad", **_MINOR},
    "melancolico": {"mood": "nostalgic", **_MINOR},
    "melancholic": {"mood": "nostalgic", **_MINOR},
    "nostalgico": {"mood": "nostalgic"}, "nostalgic": {"mood": "nostalgic"},
    "feliz": {"mood": "sunny", **_MAJOR}, "happy": {"mood": "sunny", **_MAJOR},
    "alegre": {"mood": "sunny", **_MAJOR}, "soleado": {"mood": "sunny"},
    "sunny": {"mood": "sunny"},
    "oscuro": {"mood": "dark", "brightness": 0.2, **_MINOR},
    "dark": {"mood": "dark", "brightness": 0.2, **_MINOR},
    "siniestro": {"mood": "menacing", **_MINOR}, "menacing": {"mood": "menacing", **_MINOR},
    "agresivo": {"mood": "aggressive", "energy": 0.9},
    "aggressive": {"mood": "aggressive", "energy": 0.9},
    "frio": {"mood": "cold"}, "cold": {"mood": "cold"},
    "tranquilo": {"mood": "calm", "energy": 0.25}, "calm": {"mood": "calm", "energy": 0.25},
    "relajado": {"mood": "mellow", "energy": 0.3}, "relaxed": {"mood": "mellow", "energy": 0.3},
    "chill": {"mood": "mellow", "energy": 0.3}, "suave": {"mood": "mellow", "energy": 0.3},
    "soft": {"mood": "mellow", "energy": 0.3}, "gentle": {"mood": "mellow", "energy": 0.3},
    "acogedor": {"mood": "cozy"}, "cozy": {"mood": "cozy"},
    "lluvia": {"mood": "rainy"}, "lluvioso": {"mood": "rainy"}, "rainy": {"mood": "rainy"},
    "sonador": {"mood": "dreamy"}, "dreamy": {"mood": "dreamy"},
    "neon": {"mood": "neon"},
    "euforico": {"mood": "euphoric", "energy": 0.85},
    "euphoric": {"mood": "euphoric", "energy": 0.85},
    "hipnotico": {"mood": "hypnotic"}, "hypnotic": {"mood": "hypnotic"},
    "flotante": {"mood": "floating"}, "floating": {"mood": "floating"},
    "vasto": {"mood": "vast"}, "vast": {"mood": "vast"},
    "intenso": {"mood": "intense", "energy": 0.85},
    "intense": {"mood": "intense", "energy": 0.85},
    # energy and tempo feel
    "rapido": {"energy": 0.8}, "fast": {"energy": 0.8}, "veloz": {"energy": 0.8},
    "lento": {"energy": 0.25}, "slow": {"energy": 0.25},
    "energico": {"energy": 0.85}, "energetic": {"energy": 0.85},
    "bailable": {"energy": 0.75}, "danceable": {"energy": 0.75},
    "fuerte": {"energy": 0.9}, "loud": {"energy": 0.9}, "heavy": {"energy": 0.9},
    "estudiar": {"energy": 0.3}, "study": {"energy": 0.3},
    "dormir": {"energy": 0.15}, "sleep": {"energy": 0.15},
    "brillante": {"brightness": 0.8}, "bright": {"brightness": 0.8},
    "apagado": {"brightness": 0.25}, "muffled": {"brightness": 0.25},
    # mode
    "menor": _MINOR, "minor": _MINOR, "mayor": _MAJOR, "major": _MAJOR,
}

_SOLFEGE = {"do": "c", "re": "d", "mi": "e", "fa": "f", "sol": "g", "la": "a", "si": "b"}
_ACCIDENTALS = {"#": 1, "sharp": 1, "sostenido": 1, "b": -1, "flat": -1, "bemol": -1, "": 0}
_KEY_EN = re.compile(r"\b(?:in|key of|in the key of)\s+([a-g])\s*(#|sharp|b|flat)?\s*"
                     r"(major|minor|maj|min)\b")
_KEY_ES = re.compile(r"\b(?:en|tonalidad de|en la tonalidad de)\s+(sol|do|re|mi|fa|la|si)\s*"
                     r"(#|sostenido|b|bemol)?\s*(mayor|menor)\b")
_BPM = re.compile(r"\b(\d{2,3})\s*bpm\b")


def _normalise(text: str) -> str:
    """Lower case, no accents, sharp/flat signs ASCII."""
    text = unicodedata.normalize("NFKD", text.lower().replace("♯", "#").replace("♭", "b"))
    return "".join(c for c in text if not unicodedata.combining(c))


def _words(text: str) -> str:
    """Normalised text reduced to single-space separated words ('&' reads as 'and')."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.replace("&", " and ")).split())


_TABLE = {_words(_normalise(phrase)): entry for phrase, entry in KEYWORDS.items()}
_PATTERN = re.compile(r"\b(" + "|".join(
    re.escape(p) for p in sorted(_TABLE, key=len, reverse=True)) + r")\b")


def _written_key(text: str) -> tuple[str, tuple[int, int]] | None:
    """The first key written like 'in F# minor' or 'en la menor', and its span."""
    found = []
    for regex, spanish in ((_KEY_EN, False), (_KEY_ES, True)):
        match = regex.search(text)
        if match:
            letter, accidental, quality = match.groups()
            letter = _SOLFEGE[letter] if spanish else letter
            tonic = ({"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}[letter]
                     + _ACCIDENTALS[accidental or ""]) % 12
            mode = "minor" if quality in ("minor", "min", "menor") else "major"
            found.append((match.start(), f"{NOTE_NAMES[tonic]} {mode}", match.span()))
    if not found:
        return None
    _, name, span = min(found)
    return name, span


def parse_text(text: str) -> BriefPart:
    """Read a free-text request (Spanish or English) into a BriefPart with source "text".

    Matches whole words and phrases from KEYWORDS, ignoring case and accents, for genre,
    mood, energy, brightness and mode (as `key_mode`). A written key such as "in F# minor"
    or "en la menor" becomes `key` ("F# minor"), and "120 bpm" becomes `bpm`. When two
    words set the same field, the one written first wins. Unknown text gives empty fields.
    """
    plain = _normalise(text)
    fields: dict = {}
    key = _written_key(plain)
    if key:
        fields["key"] = key[0]
        plain = plain[:key[1][0]] + " " + plain[key[1][1]:]
    bpm = _BPM.search(plain)
    if bpm and 40 <= int(bpm.group(1)) <= 250:
        fields["bpm"] = int(bpm.group(1))
    for match in _PATTERN.finditer(_words(plain)):
        for name, value in _TABLE[match.group(1)].items():
            fields.setdefault("key_mode" if name == "mode" else name, value)
    if "key" in fields:
        fields.pop("key_mode", None)
    return BriefPart(fields, "text")
