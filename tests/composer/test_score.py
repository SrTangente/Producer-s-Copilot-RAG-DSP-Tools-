from app.composer.genres import TrackSpec
from app.composer.score import (ROLE_RANGES, SONG_PLAN_SCHEMA, Automation, Reason, SectionPlan,
                                SongPlan, validate_plan, validate_score)
from app.composer.theory import chord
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
