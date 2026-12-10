import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.composer.brief import merge_parts
from app.composer.genres import GENRES
from app.composer.theory import Key
from app.ingest.image import image_part
from app.ingest.melody import melody_part
from app.ingest.reference import reference_part
from app.ingest.text import KEYWORDS, parse_text
from app.tools import AudioLoadError
from tests.conftest import SR, drum_loop
from tests.ingest.helpers import encode_with_ffmpeg, sung_melody

KNOWN_MOODS = {m for g in GENRES.values() for m in g.moods} | {"sad"}


def test_text_spanish_and_english():
    assert parse_text("algo lo-fi triste para estudiar").fields.items() >= {"genre": "lofi", "mood": "sad"}.items()
    assert parse_text("fast dark drum and bass in F minor").fields.items() >= {"genre": "dnb", "key": "F minor"}.items()
    assert parse_text("").fields == {}


def test_text_keys_in_both_languages():
    assert parse_text("en la menor").fields["key"] == "A minor"
    assert parse_text("algo en Do mayor").fields["key"] == "C major"
    assert parse_text("synthwave in F# minor").fields["key"] == "F# minor"
    assert parse_text("house in Bb major").fields["key"] == "A# major"
    assert parse_text("tranquilo en sol sostenido menor").fields["key"] == "G# minor"


def test_text_accents_variants_and_unknown():
    assert parse_text("RÁPIDO").fields == parse_text("rapido").fields == {"energy": 0.8}
    for phrase in ("drum & bass", "Drum and Bass", "dnb", "lofi", "lo fi", "LO-FI"):
        assert "genre" in parse_text(f"some {phrase} please").fields
    assert parse_text("hello world qwerty").fields == {}
    assert parse_text("drumsticks").fields == {}  # whole words only
    assert parse_text("120 bpm house").fields["bpm"] == 120
    assert parse_text("triste").fields["key_mode"] == "minor"


def test_keywords_table_is_rich_and_valid():
    assert len(KEYWORDS) >= 60
    for entry in KEYWORDS.values():
        assert set(entry) <= {"genre", "mood", "mode", "energy", "brightness"}
        assert entry.get("genre", "lofi") in GENRES
        assert entry.get("mood", "dark") in KNOWN_MOODS
        assert entry.get("mode", "minor") in ("major", "minor")


def test_melody_from_sung_sines(make_wav):
    y = sung_melody([60, 62, 64, 67], note_s=0.5, vibrato_cents=20, noise=0.02)
    part = melody_part(Path(make_wav(y, 22050)), bpm_hint=120)
    assert [p for _, _, p in part.fields["motif"]] == [60, 62, 64, 67]
    assert part.source == "melody"
    starts = [s for s, _, _ in part.fields["motif"]]
    assert starts == pytest.approx([0, 1, 2, 3], abs=0.5)
    assert Key.parse(part.fields["key"]).tonic in range(12)


def test_silent_or_noisy_hum_is_ignored(make_wav):  # Review Focus 1
    assert melody_part(Path(make_wav(np.zeros(SR, np.float32))), None) is None
    noise = np.random.default_rng(0).standard_normal(SR).astype(np.float32) * 0.3
    assert melody_part(Path(make_wav(noise)), None) is None


def test_garbage_file_raises_audio_load_error(tmp_path):
    junk = tmp_path / "junk.webm"
    junk.write_bytes(b"not audio at all" * 10)
    with pytest.raises(AudioLoadError):
        melody_part(junk, None)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_browser_webm_is_decoded(tmp_path):  # Review Focus 5
    path = encode_with_ffmpeg(sung_melody([57, 60, 64], 0.5), tmp_path / "hum.webm")
    assert melody_part(path, 100) is not None


def test_reference_part(make_wav):
    part = reference_part(Path(make_wav(drum_loop(seconds=8, bpm=124))))
    assert part.source == "reference" and part.fields["bpm"] == pytest.approx(124, abs=3)
    assert set(part.fields) == {"bpm", "key", "brightness", "energy"}
    assert 0 <= part.fields["energy"] <= 1 and 0 <= part.fields["brightness"] <= 1
    assert "motif" not in part.fields


def test_dark_image_is_minor(tmp_path):
    p = tmp_path / "night.png"; Image.new("RGB", (100, 100), (10, 15, 40)).save(p)
    assert image_part(p).fields["key_mode"] == "minor"


def test_bright_saturated_image(tmp_path):
    p = tmp_path / "sun.png"; Image.new("RGB", (80, 50), (255, 200, 0)).save(p)
    part = image_part(p)
    assert part.source == "image" and part.fields["key_mode"] == "major"
    assert part.fields["brightness"] > 0.6 and part.fields["energy"] > 0.8
    assert part.fields["mood"] in KNOWN_MOODS


def test_non_image_is_rejected(tmp_path):
    p = tmp_path / "x.png"; p.write_bytes(b"definitely not a picture")
    with pytest.raises(ValueError):
        image_part(p)


def test_image_part_feeds_merge(tmp_path):
    p = tmp_path / "night.png"; Image.new("RGB", (64, 64), (10, 15, 40)).save(p)
    brief = merge_parts([image_part(p)], 90, 3)
    assert brief.key.mode == "minor" and brief.provenance["key"] == "image"
