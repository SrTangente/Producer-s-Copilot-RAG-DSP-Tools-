import pytest

from app.composer.brief import BriefPart, SongBrief, merge_parts
from app.composer.genres import GENRES
from app.composer.theory import Key, chord

PRESETS = {
    "sub_bass", "reese_bass", "pluck_bass", "bass_808", "warm_pad", "glass_pad",
    "saw_lead", "square_lead", "fm_epiano", "fm_bell", "ks_guitar", "ks_pluck",
    "kick_house", "kick_lofi", "kick_808", "kick_dnb", "snare_tight", "snare_lofi",
    "snare_dnb", "clap", "hat_closed", "hat_open", "vinyl_crackle", "tape_hiss", "riser",
}
ROLES = {"kick", "snare", "clap", "hat_closed", "hat_open", "bass", "pad", "lead",
         "pluck", "keys", "texture", "fx"}
DRUM_ROLES = {"kick", "snare", "clap", "hat_closed", "hat_open"}


def test_genre_templates_are_consistent():
    assert set(GENRES) == {"lofi", "house", "synthwave", "ambient", "trap", "dnb"}
    for g in GENRES.values():
        lo, hi = g.bpm_range
        assert lo <= hi
        assert g.mode_bias in ("major", "minor")
        assert len(g.progressions) >= 4 and len(g.forms) >= 2
        for prog in g.progressions:
            for roman in prog:
                chord(roman, Key(0, g.mode_bias))  # parses
        assert g.lufs_target == (-16.0 if g.id == "ambient" else -14.0)
        assert g.true_peak_ceiling == -1.0


def test_genre_tempo_ranges():
    expected = {"lofi": (70, 90), "house": (120, 126), "synthwave": (85, 110),
                "ambient": (60, 90), "trap": (130, 150), "dnb": (170, 176)}
    assert {k: g.bpm_range for k, g in GENRES.items()} == expected


def test_tracks_patterns_and_forms_are_well_formed():
    for g in GENRES.values():
        ids = [t.id for t in g.default_tracks]
        assert len(ids) == len(set(ids))
        for t in g.default_tracks:
            assert t.role in ROLES and t.preset in PRESETS
        assert all(0 <= s <= 15 for s in g.bass_pattern) and g.bass_pattern
        sections = {name for form in g.forms for name, _ in form}
        for name, pattern in g.drum_patterns.items():
            assert name in sections or name == "default"
            assert set(pattern) <= DRUM_ROLES
            assert all(0 <= s <= 15 for steps in pattern.values() for s in steps)
        for form in g.forms:  # every section resolves to a drum pattern
            for name, bars in form:
                assert bars > 0
                assert name in g.drum_patterns or "default" in g.drum_patterns
    assert "kick" in [t.id for t in GENRES["house"].default_tracks]


def test_forms_last_60_to_180_seconds_across_tempo_range():
    for g in GENRES.values():
        for form in g.forms:
            bars = sum(b for _, b in form)
            for bpm in g.bpm_range:
                assert 60 <= bars * 4 * 60 / bpm <= 180, (g.id, bpm, bars)


def test_priority_text_beats_reference_and_records_provenance():
    parts = [BriefPart({"bpm": 70, "genre": "ambient"}, "reference"),
             BriefPart({"genre": "house", "energy": 0.9}, "text")]
    b = merge_parts(parts, duration_s=90, seed=1)
    assert b.genre == "house" and b.provenance["genre"] == "text"
    assert 120 <= b.bpm <= 126  # reference tempo out of the house range is dropped
    assert b.provenance["bpm"] == "default"


def test_priority_order_text_melody_reference_image():
    parts = [BriefPart({"mood": "m-image"}, "image"),
             BriefPart({"mood": "m-ref"}, "reference"),
             BriefPart({"mood": "m-melody"}, "melody")]
    b = merge_parts(parts, 90, 1)
    assert (b.mood, b.provenance["mood"]) == ("m-melody", "melody")


def test_tempo_is_folded_into_genre_range():
    b = merge_parts([BriefPart({"genre": "house", "bpm": 62}, "text")], 90, 1)
    assert b.bpm == 124 and b.provenance["bpm"] == "text"
    b = merge_parts([BriefPart({"genre": "dnb", "bpm": 87}, "melody")], 90, 1)
    assert b.bpm == 174


def test_lower_priority_tempo_used_when_higher_is_unusable():
    parts = [BriefPart({"bpm": 100}, "text"), BriefPart({"bpm": 122}, "reference"),
             BriefPart({"genre": "house"}, "text")]
    b = merge_parts(parts, 90, 1)
    assert b.bpm == 122 and b.provenance["bpm"] == "reference"


def test_defaults_when_nothing_given():
    b = merge_parts([], duration_s=90, seed=7)
    assert b.genre in GENRES and b.provenance["genre"] == "default"
    assert merge_parts([], 90, 7) == b  # same seed, same brief
    lo, hi = GENRES[b.genre].bpm_range
    assert lo <= b.bpm <= hi
    assert 0 <= b.energy <= 1 and 0 <= b.brightness <= 1
    assert b.instruments and b.motif is None and b.seed == 7


def test_different_seeds_vary():
    assert len({merge_parts([], 90, s).genre for s in range(40)}) > 1


def test_key_accepts_string_or_key_and_unparseable_is_noted():
    b = merge_parts([BriefPart({"key": Key(9, "minor")}, "text")], 90, 1)
    assert b.key == Key(9, "minor")
    b = merge_parts([BriefPart({"key": "nonsense"}, "text")], 90, 1)
    assert b.provenance["key"] == "default" and any("key" in n for n in b.notes)


def test_key_mode_fills_a_missing_key_only():
    b = merge_parts([BriefPart({"key_mode": "minor"}, "image")], 90, 4)
    assert b.key.mode == "minor" and b.provenance["key"] == "image"
    b2 = merge_parts([BriefPart({"key_mode": "minor"}, "image")], 90, 4)
    assert b2.key == b.key  # tonic comes from the seeded RNG
    full = merge_parts([BriefPart({"key_mode": "minor"}, "text"),
                        BriefPart({"key": "C major"}, "reference")], 90, 4)
    assert full.key == Key(0, "major") and full.provenance["key"] == "reference"
    bad = merge_parts([BriefPart({"key_mode": "dorian"}, "text")], 90, 4)
    assert bad.provenance["key"] == "default" and any("key_mode" in n for n in bad.notes)


def test_values_are_clamped_and_unknown_genre_noted():
    b = merge_parts([BriefPart({"energy": 3, "brightness": -1, "genre": "polka"}, "text")], 90, 1)
    assert (b.energy, b.brightness) == (1.0, 0.0)
    assert b.provenance["genre"] == "default" and any("polka" in n for n in b.notes)


def test_motif_passes_through():
    motif = [(0.0, 1.0, 60), (1.0, 1.0, 62)]
    b = merge_parts([BriefPart({"motif": motif}, "melody")], 90, 1)
    assert b.motif == motif and b.provenance["motif"] == "melody"


def test_duration_clamped():
    assert merge_parts([], 30, 1).duration_s == 60
    assert merge_parts([], 999, 1).duration_s == 180


def test_does_not_touch_global_random():
    import random
    random.seed(5)
    expected = random.random()
    random.seed(5)
    merge_parts([], 90, 3)
    assert random.random() == expected


def test_roundtrip():
    b = merge_parts([BriefPart({"key": "F# minor"}, "text")], 90, 3)
    assert b.to_dict()["key"] == "F# minor"
    assert SongBrief.from_dict(b.to_dict()) == b


def test_roundtrip_with_motif_through_json():
    import json
    motif = [(0.0, 1.5, 60), (1.5, 0.5, 64)]
    b = merge_parts([BriefPart({"motif": motif}, "melody")], 90, 3)
    assert SongBrief.from_dict(json.loads(json.dumps(b.to_dict()))) == b


def test_invalid_source_rejected():
    with pytest.raises(ValueError):
        BriefPart({}, "psychic")


def test_progressions_are_diatonic_in_both_modes():
    for g in GENRES.values():
        for mode in ("major", "minor"):
            progs = g.progressions_for(mode)
            assert len(progs) >= 2, (g.id, mode)
            scale = Key(0, mode).scale()
            for prog in progs:
                for roman in prog:
                    pcs = chord(roman, Key(0, mode))
                    assert pcs[0] in scale, (g.id, mode, roman)
                    numeral = roman.rstrip("0123456789msuajdi°")  # strip suffix
                    raised_ok = mode == "minor" and numeral == "V"  # harmonic-minor dominant
                    for pc in pcs:
                        assert pc in scale or (raised_ok and pc == 11), (g.id, mode, roman)


def test_progressions_for_selects_by_mode_bias():
    g = GENRES["house"]
    assert g.progressions_for(g.mode_bias) is g.progressions
    assert g.progressions_for("major") is g.alt_progressions


def test_every_drum_track_is_used_by_a_pattern():
    for g in GENRES.values():
        used = {role for p in g.drum_patterns.values() for role, steps in p.items() if steps}
        for t in g.default_tracks:
            if t.role in DRUM_ROLES:
                assert t.id in used, (g.id, t.id)


def test_section_patterns_are_not_aliased():
    g = GENRES["lofi"]
    assert g.drum_patterns["intro"]["hat_closed"] is not g.drum_patterns["default"]["hat_closed"]


def test_house_hats_do_not_collide():
    p = GENRES["house"].drum_patterns["default"]
    assert not set(p["hat_closed"]) & set(p["hat_open"])


def test_invalid_instruments_and_motif_are_skipped_with_notes():
    parts = [BriefPart({"instruments": "bass", "motif": [(0, 1)]}, "text"),
             BriefPart({"instruments": ["pad"], "motif": [[0, 1, 60]]}, "melody")]
    b = merge_parts(parts, 90, 1)
    assert b.instruments == ["pad"] and b.provenance["instruments"] == "melody"
    assert b.motif == [(0.0, 1.0, 60)] and b.provenance["motif"] == "melody"
    assert any("instruments" in n for n in b.notes) and any("motif" in n for n in b.notes)
    bad = merge_parts([BriefPart({"motif": [(0, 1, "x")], "instruments": [1]}, "text")], 90, 1)
    assert bad.motif is None and bad.provenance["motif"] == "default"


def test_nan_energy_is_noted():
    b = merge_parts([BriefPart({"energy": float("nan")}, "text")], 90, 1)
    assert b.provenance["energy"] == "default" and any("energy" in n for n in b.notes)
    assert 0 <= b.energy <= 1
