import pytest

from app.composer.genres import TrackSpec
from app.composer.score import (MAX_DECISION_CHARS, MAX_MOTIF_BARS, MAX_MOTIF_NOTES,
                                MAX_REASON_SOURCES, MAX_REASONS, MAX_SECTION_NAME, MAX_SECTIONS,
                                MAX_TRACKS, ROLE_RANGES, ROLES, Note, SONG_PLAN_SCHEMA,
                                Automation, Reason, SectionPlan, SongPlan, validate_plan,
                                validate_score)
from app.composer.theory import chord, split_roman
from app.dsp.presets import PRESET_NAMES


def _good_plan():
    return SongPlan(
        sections=[SectionPlan("intro", 4, 0.3, ["i", "VI", "III", "VII"], ["kick", "bass"])],
        tracks=[TrackSpec("kick", "kick", "kick_house"), TrackSpec("bass", "bass", "sub_bass")],
        motif=[(0.0, 1.0, 57), (1.0, 0.5, 60)],
        automations=[Automation("bass", "cutoff", "intro", 0.2, 0.9)],
        reasons=[Reason("Minor key for mood", ["k1"])])


def test_plan_fixes(brief_am_house):
    plan = SongPlan(sections=[SectionPlan("A", 0, 2.0, ["XIV"], ["ghost"])],
                    tracks=[TrackSpec("bass", "bass", "no_such_preset")], motif=None,
                    automations=[], reasons=[])
    fixed, fixes = validate_plan(plan, brief_am_house)
    s = fixed.sections[0]
    assert s.bars >= 1 and 0 <= s.energy <= 1
    assert all(chord(c, brief_am_house.key) for c in s.chords)  # bad roman replaced
    assert "ghost" not in s.tracks
    assert fixed.tracks[0].preset in PRESET_NAMES
    assert fixes


def test_valid_plan_needs_no_fixes(brief_am_house):
    fixed, fixes = validate_plan(_good_plan(), brief_am_house)
    assert fixes == []
    assert fixed == _good_plan()


def test_invalid_roman_uses_same_bar_of_first_progression(brief_am_house):
    plan = _good_plan()
    plan.sections[0].chords = ["i", "XIV", "III", "bogus", "i", "ii"]
    fixed, _ = validate_plan(plan, brief_am_house)
    assert fixed.sections[0].chords[1] == "VI"   # house minor progression [0] = i VI III VII
    assert fixed.sections[0].chords[3] == "VII"
    assert fixed.sections[0].chords[5] == "ii"   # valid roman kept


def test_unknown_preset_takes_default_track_preset_of_same_role(brief_am_house):
    plan = _good_plan()
    plan.tracks[1] = TrackSpec("bass", "bass", "nope", pan=0.3)
    fixed, _ = validate_plan(plan, brief_am_house)
    assert fixed.tracks[1].preset in PRESET_NAMES and fixed.tracks[1].pan == 0.3


def test_automation_and_clamping(brief_am_house):
    plan = _good_plan()
    plan.automations = [Automation("bass", "gain", "intro", -0.5, 1.5),
                        Automation("ghost", "gain", "intro", 0, 1),
                        Automation("bass", "gain", "nowhere", 0, 1)]
    fixed, fixes = validate_plan(plan, brief_am_house)
    assert fixed.automations == [Automation("bass", "gain", "intro", 0.0, 1.0)]
    assert len(fixes) == 3


def test_score_notes_in_range_and_key(score_from_fixture):
    fixed, fixes = validate_score(score_from_fixture)
    for t in fixed.tracks:
        if t.spec.role in ROLE_RANGES:
            lo, hi = ROLE_RANGES[t.spec.role]
            assert all(lo <= n.pitch <= hi for n in t.notes)
        assert all(0 <= n.start < fixed.total_beats for n in t.notes)
    assert fixes


def test_score_details(score_from_fixture):
    fixed, _ = validate_score(score_from_fixture)
    bass, lead, kick = fixed.tracks
    assert len(bass.notes) == 4                       # two out-of-time notes dropped
    scale = set(fixed.key.scale())
    assert all(n.pitch % 12 in scale for n in bass.notes)
    assert lead.notes[0].pitch == 88                  # 100 moved down an octave
    assert lead.notes[-1].pitch == 61                 # chord_tone on suffixed chord stays
    assert lead.notes[1].pitch % 12 in scale          # non-flagged note snapped
    assert kick.notes[0].pitch == 36                  # drums untouched


def test_schema_matches_to_dict_keys():
    d = _good_plan().to_dict()
    props = SONG_PLAN_SCHEMA["properties"]
    assert set(d) == set(props) == set(SONG_PLAN_SCHEMA["required"])
    for key in ("sections", "tracks", "automations", "reasons"):
        item_schema = props[key]["items"]
        assert set(d[key][0]) == set(item_schema["properties"]) == set(item_schema["required"])
        assert item_schema["additionalProperties"] is False
    assert SONG_PLAN_SCHEMA["additionalProperties"] is False


def test_schema_uses_only_allowed_keywords():
    allowed = {"type", "properties", "required", "items", "enum", "additionalProperties",
               "description"}

    def walk(node):
        assert set(node) <= allowed
        for sub in node.get("properties", {}).values():
            walk(sub)
        if "items" in node:
            walk(node["items"])
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
    walk(SONG_PLAN_SCHEMA)


def test_round_trip():
    plan = _good_plan()
    assert SongPlan.from_dict(plan.to_dict()) == plan
    none_motif = SongPlan([], [], None, [], [])
    assert SongPlan.from_dict(none_motif.to_dict()) == none_motif


def test_score_to_dict_is_json_friendly(score_from_fixture):
    import json
    d = score_from_fixture.to_dict()
    assert d["key"] == "A minor"
    json.dumps(d)


@pytest.mark.parametrize("roman,expected", [
    ("VI", ("VI", "")), ("VII", ("VII", "")), ("iv", ("iv", "")), ("ii°", ("ii", "°")),
    ("Imaj7", ("I", "maj7")), ("isus2", ("i", "sus2"))])
def test_split_roman(roman, expected):
    assert split_roman(roman) == expected


def _chord_tone_score(score, chords):
    """Return the lead pitch of a flagged C# (61) in bar 0 of a one-section score."""
    lead = score.tracks[1]
    lead.notes = [Note(0.0, 1.0, 61, 0.8, chord_tone=True)]
    score.sections[0].chords = chords
    fixed, _ = validate_score(score)
    return fixed.tracks[1].notes[0].pitch


def test_chord_tone_snaps_in_plain_chord(score_from_fixture):
    assert _chord_tone_score(score_from_fixture, ["VI", "VI"]) != 61


@pytest.mark.parametrize("roman", ["V7", "IVmaj7"])
def test_chord_tone_kept_in_suffixed_chord(score_from_fixture, roman):
    assert _chord_tone_score(score_from_fixture, [roman, roman]) == 61


def test_roles_are_the_composer_roles():
    from app.composer.parts import CHORD_ROLES, DRUM_PITCHES, MELODIC_ROLES
    assert set(DRUM_PITCHES) | set(MELODIC_ROLES) | set(CHORD_ROLES) | {"bass"} <= set(ROLES)
    assert set(ROLE_RANGES) <= set(ROLES)
    assert {"fx", "texture"} <= set(ROLES)


def test_oversized_bogus_plan_is_bounded(brief_am_house):
    tracks = [TrackSpec(f"t{i}", "pad", "warm_pad") for i in range(50)]
    tracks.insert(1, TrackSpec("t0", "bass", "sub_bass"))       # duplicate id
    tracks.insert(2, TrackSpec("kazoo", "kazoo", "warm_pad"))   # unknown role
    sections = [SectionPlan("x" * 500 if i == 0 else f"s{i}", 4, 0.5, ["i"],
                            ["t0", "kazoo", "t30"]) for i in range(30)]
    plan = SongPlan(
        sections=sections, tracks=tracks,
        motif=[(i * 0.25, 0.25, 60 + i % 12) for i in range(200)] + [(0.0, 1.0, 300)],
        automations=[Automation("t0", "cutoff", "x" * 500, 0.1, 0.9)],
        reasons=[Reason("y" * 5000, [f"k{i}" for i in range(20)]) for _ in range(40)])
    fixed, fixes = validate_plan(plan, brief_am_house)

    assert len(fixed.tracks) == MAX_TRACKS
    ids = [t.id for t in fixed.tracks]
    assert len(set(ids)) == len(ids) and "kazoo" not in ids
    assert fixed.tracks[0] == TrackSpec("t0", "pad", "warm_pad")  # the first t0 is kept
    assert all(t.role in ROLES for t in fixed.tracks)
    assert len(fixed.sections) == MAX_SECTIONS
    assert all(len(s.name) <= MAX_SECTION_NAME for s in fixed.sections)
    assert all(set(s.tracks) <= set(ids) for s in fixed.sections)  # kazoo, t30 dropped
    # the automation follows its section's shortened name
    assert [a.section for a in fixed.automations] == [fixed.sections[0].name]
    length = sum(s.bars for s in fixed.sections) * 4
    assert 0 < len(fixed.motif) <= MAX_MOTIF_NOTES
    assert all(0 <= p <= 127 and 0 <= s < length for s, _, p in fixed.motif)
    assert len(fixed.reasons) == MAX_REASONS
    assert all(len(r.decision) <= MAX_DECISION_CHARS and len(r.sources) <= MAX_REASON_SOURCES
               for r in fixed.reasons)
    assert fixes and all(len(f) < 400 for f in fixes)
    assert validate_plan(fixed, brief_am_house)[1] == []  # bounded plans are stable


def test_motif_notes_outside_the_song_are_dropped(brief_am_house):
    plan = _good_plan()  # 4 bars = 16 beats
    plan.motif = [(0.0, 1.0, 57), (15.5, 0.5, 60), (16.0, 1.0, 60), (-1.0, 1.0, 60),
                  (2.0, 1.0, -3)]
    fixed, fixes = validate_plan(plan, brief_am_house)
    assert fixed.motif == [(0.0, 1.0, 57), (15.5, 0.5, 60)]
    assert fixes
    plan.motif = [(20.0, 1.0, 60)]
    assert validate_plan(plan, brief_am_house)[0].motif is None


def test_a_dense_four_bar_motif_is_kept_whole(brief_am_house):  # R40
    plan = _good_plan()  # 4 bars = 16 beats
    plan.motif = [(i * 0.25, 0.25, 57 + i % 12) for i in range(64)]  # 16ths over 4 bars
    assert MAX_MOTIF_NOTES == MAX_MOTIF_BARS * 16 == 64
    fixed, fixes = validate_plan(plan, brief_am_house)
    assert fixes == [] and fixed.motif == plan.motif
