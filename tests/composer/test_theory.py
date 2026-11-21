import pytest

from app.composer.theory import (
    NOTE_NAMES,
    Key,
    chord,
    hz_to_midi,
    midi_to_hz,
    snap_to_scale,
    voice,
)
from app.tools import KEY_NAMES


def test_note_names_shared():
    assert NOTE_NAMES == KEY_NAMES


def test_parse_keys():
    assert Key.parse("Am") == Key(9, "minor")
    assert Key.parse("F# major") == Key(6, "major")
    assert Key.parse("C") == Key(0, "major")
    assert Key.parse("Bb minor") == Key(10, "minor")
    assert Key.parse("a MINOR") == Key(9, "minor")
    assert Key.parse("C#m") == Key(1, "minor")
    assert Key.parse("CM") == Key(0, "minor")


@pytest.mark.parametrize("bad", ["", "H major", "A lydian", "Am7", "xyz"])
def test_parse_rejects(bad):
    with pytest.raises(ValueError):
        Key.parse(bad)


def test_minor_scale():
    assert Key(9, "minor").scale() == [9, 11, 0, 2, 4, 5, 7]


def test_major_scale():
    assert Key(0, "major").scale() == [0, 2, 4, 5, 7, 9, 11]


@pytest.mark.parametrize("roman,expected", [
    ("i", [9, 0, 4]), ("VI", [5, 9, 0]), ("iv7", [2, 5, 9, 0]),
    ("VII", [7, 11, 2]), ("isus2", [9, 11, 4]), ("ii°", [11, 2, 5]),
    ("isus4", [9, 2, 4]), ("iidim", [11, 2, 5]),
])
def test_chords_in_a_minor(roman, expected):
    assert chord(roman, Key(9, "minor")) == expected


def test_major_extensions():
    assert chord("Imaj7", Key(0, "major")) == [0, 4, 7, 11]
    assert chord("V9", Key(0, "major")) == [7, 11, 2, 5, 9]
    assert chord("V7", Key(0, "major")) == [7, 11, 2, 5]
    assert chord("IV7", Key(0, "major")) == [5, 9, 0, 4]


@pytest.mark.parametrize("bad", ["", "VIII", "Iv", "i13", "xyz", "Imaj", "bVII", "#IV"])
def test_chord_rejects(bad):
    with pytest.raises(ValueError):
        chord(bad, Key(0, "major"))


def test_voice_in_range():
    notes = voice([9, 0, 4], 48, 72)
    assert all(48 <= n <= 72 for n in notes)
    assert sorted(n % 12 for n in notes) == [0, 4, 9]
    assert notes == sorted(notes)
    assert max(notes) - min(notes) == 7


def test_voice_narrow_range():
    with pytest.raises(ValueError):
        voice([0, 4, 7], 60, 70)


def test_hz_roundtrip():
    assert midi_to_hz(69) == 440.0
    assert hz_to_midi(261.6256) == pytest.approx(60, abs=1e-3)


def test_snap():
    assert snap_to_scale(61, Key(0, "major")) == 60
    assert snap_to_scale(64, Key(0, "major")) == 64
    assert snap_to_scale(66, Key(0, "major")) == 65


def test_voice_no_fit():
    with pytest.raises(ValueError, match="no voicing"):
        voice([], 48, 72)
