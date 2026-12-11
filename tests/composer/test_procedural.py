import random
from dataclasses import replace
from statistics import mean
from types import SimpleNamespace

import pytest

from app.composer.brief import BriefPart, merge_parts
from app.composer.genres import GENRES
from app.composer.procedural import _automations, expand_plan, plan_procedural, target_bars
from app.composer.score import BEATS_PER_BAR, validate_plan, validate_score
from app.composer.theory import chord, split_roman

DRUMS = ("kick", "snare", "clap", "hat_closed", "hat_open")


def _chord_at(score, beat):
    start = 0.0
    for sec in score.sections:
        end = start + sec.bars * BEATS_PER_BAR
        if beat < end:
            return sec.chords[int((beat - start) // BEATS_PER_BAR) % len(sec.chords)]
        start = end
    raise AssertionError(f"beat {beat} is past the end of the song")


def lead_strong_beat_chord_ratio(score):
    """Share of lead notes starting on beat 1 of a bar whose pitch is in that bar's chord."""
    lead = next(t for t in score.tracks if t.spec.role == "lead")
    downbeats = [n for n in lead.notes if n.start % BEATS_PER_BAR == 0]
    hits = sum(n.pitch % 12 in chord(_chord_at(score, n.start), score.key) for n in downbeats)
    return hits / len(downbeats)


def _track(score, role):
    return next(t for t in score.tracks if t.spec.role == role)


def _song(genre, seconds=90, seed=3, **fields):
    brief = merge_parts([BriefPart({"genre": genre, **fields}, "text")], seconds, seed)
    plan = plan_procedural(brief)
    return brief, plan, expand_plan(plan, brief)


def _ending_start(score):
    return score.total_beats - score.sections[-1].bars * BEATS_PER_BAR


def _check_melody_ending(score, track):
    """A melody silent before the ending stays silent; one that plays on holds the tonic's
    root or third. Returns the melody's notes in the ending."""
    ending = score.sections[-1]
    notes = [n for n in track.notes if n.start >= _ending_start(score)]
    if track.spec.id not in ending.tracks:
        assert notes == []
    else:
        assert notes
        root_and_third = chord(ending.chords[0], score.key)[:2]
        assert all(n.pitch % 12 in root_and_third for n in notes)
    return notes


class FakeKB:
    def __init__(self):
        self.queries = []

    def search(self, query, k, genre=None):
        self.queries.append((query, k, genre))
        return [(SimpleNamespace(id=f"chunk-{len(self.queries)}"), 0.9)]


@pytest.mark.parametrize("genre", list(GENRES))
def test_full_song_per_genre(genre):
    brief = merge_parts([BriefPart({"genre": genre}, "text")], 90, seed=3)
    score = expand_plan(plan_procedural(brief), brief)
    seconds = score.total_beats * 60 / score.bpm
    assert abs(seconds - 90) <= 60 / score.bpm * 4  # within one bar
    assert {"kick", "bass"} <= {t.spec.role for t in score.tracks} or genre == "ambient"
    assert validate_score(score)[1] == []  # nothing needed fixing


def test_score_carries_its_genre():
    b = merge_parts([BriefPart({"genre": "ambient"}, "text")], 60, seed=3)
    score = expand_plan(plan_procedural(b), b)
    assert score.genre == "ambient" and score.to_dict()["genre"] == "ambient"


def test_deterministic():
    b = merge_parts([], 90, seed=11)
    assert expand_plan(plan_procedural(b), b).to_dict() == expand_plan(plan_procedural(b), b).to_dict()


def test_motif_is_used():
    motif = [(0, 1, 60), (1, 1, 62), (2, 1, 64), (3, 1, 67)]
    b = merge_parts([BriefPart({"genre": "synthwave", "key": "C major", "motif": motif}, "melody")], 90, 1)
    lead = next(t for t in expand_plan(plan_procedural(b), b).tracks if t.spec.role == "lead")
    assert [n.pitch % 12 for n in lead.notes[:4]] == [0, 2, 4, 7]


def test_chord_tones_on_strong_beats():
    b = merge_parts([BriefPart({"genre": "house"}, "text")], 90, 5)
    s = expand_plan(plan_procedural(b), b)
    # every lead note on beat 1 of a bar belongs to that bar's chord
    assert lead_strong_beat_chord_ratio(s) == 1.0


@pytest.mark.parametrize("genre", list(GENRES))
@pytest.mark.parametrize("seconds", [60, 120, 180])
def test_plan_is_valid_and_fits_duration(genre, seconds):
    brief = merge_parts([BriefPart({"genre": genre}, "text")], seconds, seed=7)
    plan = plan_procedural(brief)
    assert validate_plan(plan, brief)[1] == []
    bars = sum(s.bars for s in plan.sections)
    assert abs(bars * 4 * 60 / brief.bpm - seconds) <= 4 * 60 / brief.bpm


@pytest.mark.parametrize("genre", list(GENRES))
def test_sections_contrast(genre):
    plan = plan_procedural(merge_parts([BriefPart({"genre": genre}, "text")], 90, seed=2))
    peak = max(plan.sections, key=lambda s: s.energy)
    assert set(peak.tracks) == {t.id for t in plan.tracks}  # the drop/chorus has everything
    assert plan.sections[-1].name == "ending"
    for low in (plan.sections[0], plan.sections[-2]):  # intro and outro
        assert low.energy < peak.energy
        assert len(low.tracks) < len(peak.tracks)


def test_reasons_without_kb_have_no_sources():
    plan = plan_procedural(merge_parts([], 90, seed=4))
    assert len(plan.reasons) >= 4
    assert all(r.decision and r.sources == [] for r in plan.reasons)


def test_reasons_cite_kb():
    kb = FakeKB()
    brief = merge_parts([BriefPart({"genre": "lofi"}, "text")], 90, seed=4)
    plan = plan_procedural(brief, kb=kb)
    assert all(r.sources for r in plan.reasons)
    assert all(q.startswith("lofi ") and k == 1 and g == "lofi" for q, k, g in kb.queries)


def test_expand_fits_a_plan_of_the_wrong_length():
    brief = merge_parts([BriefPart({"genre": "house"}, "text")], 90, seed=8)
    plan = plan_procedural(brief)
    plan.sections = [replace(s, bars=s.bars * 3) for s in plan.sections]
    score = expand_plan(plan, brief)
    assert abs(score.total_beats * 60 / score.bpm - 90) <= 4 * 60 / score.bpm
    assert validate_score(score)[1] == []


def test_trap_bass_is_an_octave_down():
    trap = merge_parts([BriefPart({"genre": "trap"}, "text")], 90, seed=3)
    house = merge_parts([BriefPart({"genre": "house"}, "text")], 90, seed=3)
    trap_bass = _track(expand_plan(plan_procedural(trap), trap), "bass").notes
    house_bass = _track(expand_plan(plan_procedural(house), house), "bass").notes
    assert max(n.pitch for n in trap_bass) < min(n.pitch for n in house_bass)


def test_bass_plays_chord_roots_on_the_genre_pattern():
    brief = merge_parts([BriefPart({"genre": "house"}, "text")], 90, seed=3)
    score = expand_plan(plan_procedural(brief), brief)
    steps = set(GENRES["house"].bass_pattern)
    body = [n for n in _track(score, "bass").notes if n.start < _ending_start(score)]
    assert body
    for note in body:
        assert round(note.start % 4 * 4) in steps
        assert note.pitch % 12 == chord(_chord_at(score, note.start), score.key)[0]
        assert note.chord_tone


def test_pad_voice_leading_moves_little():
    brief = merge_parts([BriefPart({"genre": "synthwave"}, "text")], 90, seed=6)
    pad = _track(expand_plan(plan_procedural(brief), brief), "pad").notes
    chords = {}
    for note in pad:
        chords.setdefault(note.start, []).append(note.pitch)
    voicings = [sorted(v) for _, v in sorted(chords.items())]
    assert len(voicings) > 4
    for prev, cur in zip(voicings, voicings[1:]):
        assert sum(min(abs(p - c) for c in prev) for p in cur) <= 3 * len(cur)
    assert all(n.chord_tone for n in pad)


def test_swing_delays_odd_sixteenths():
    brief = merge_parts([BriefPart({"genre": "lofi"}, "text")], 90, seed=3)
    kick = _track(expand_plan(plan_procedural(brief), brief), "kick").notes
    offsets = {round(n.start % 4, 4) for n in kick}
    assert round(1.75 + GENRES["lofi"].swing / 12, 4) in offsets  # step 7, swung
    assert 1.75 not in offsets


def test_drum_fill_before_section_change():
    brief = merge_parts([BriefPart({"genre": "house"}, "text")], 90, seed=3)
    score = expand_plan(plan_procedural(brief), brief)
    clap = _track(score, "clap").notes
    start, checked = 0, 0
    for sec in score.sections[:-1]:  # every section followed by a change
        last_bar = start + (sec.bars - 1) * 4
        if "clap" in sec.tracks:
            in_fill = [n for n in clap if last_bar <= n.start < last_bar + 4]
            before = [n for n in clap if last_bar - 4 <= n.start < last_bar]
            assert len(in_fill) > len(before)
            checked += 1
        start += sec.bars * 4
    assert checked


def test_retrograde_in_contrast_sections():
    motif = [(0, 1, 60), (1, 1, 62), (2, 1, 64), (3, 1, 67)]
    b = merge_parts([BriefPart({"genre": "synthwave", "key": "C major", "motif": motif,
                                "energy": 1.0}, "melody")], 90, 1)
    score = expand_plan(plan_procedural(b), b)
    lead = _track(score, "lead").notes
    start = 0
    for sec in score.sections:
        if sec.name == "chorus":
            # the chorus opens with the motif backwards: G E D C, so beats 2 and 3 are E, D
            bar = [n.pitch % 12 for n in lead if start <= n.start < start + 4]
            assert bar[1:3] == [4, 2]
            break
        start += sec.bars * 4
    else:
        pytest.fail("no chorus")


@pytest.mark.parametrize("genre", [g for g in GENRES if g != "ambient"])
def test_every_genre_but_ambient_has_a_melody_without_a_motif(genre):
    for seed in range(5):
        _, _, score = _song(genre, seed=seed)
        melodic = [t for t in score.tracks if t.spec.role in ("lead", "pluck")]
        assert any(t.notes for t in melodic)


@pytest.mark.parametrize("genre", list(GENRES))
def test_seed_sweep(genre):
    durations = random.Random(genre)
    for seed in range(10):
        brief, plan, score = _song(genre, durations.randint(60, 180), seed)
        assert validate_plan(plan, brief)[1] == []
        assert validate_score(score)[1] == []
        bar_s = BEATS_PER_BAR * 60 / score.bpm
        assert abs(score.total_beats * 60 / score.bpm - brief.duration_s) <= bar_s

        # the song closes on the tonic, the intro and outro bodies sit on the 4-bar grid
        ending, outro, intro = score.sections[-1], score.sections[-2], score.sections[0]
        assert ending.name == "ending" and 1 <= ending.bars <= 4
        assert split_roman(_chord_at(score, score.total_beats - 1))[0] in ("i", "I")
        assert intro.bars % 4 == 0 and outro.bars % 4 == 0
        if genre in ("house", "dnb"):  # every form of theirs opens with 8+ bars
            assert intro.bars % 8 == 0

        # the ending: one downbeat hit, then only sustain; the melody lands on the tonic
        end_start = _ending_start(score)
        for track in score.tracks:
            if track.spec.role in DRUMS:
                assert all(n.start == end_start for n in track.notes if n.start >= end_start)
        assert set(ending.tracks) <= set(outro.tracks) | {
            t.spec.id for t in score.tracks if t.spec.role in ("kick", "hat_open")}
        for track in score.tracks:
            if track.spec.role in ("lead", "pluck"):
                _check_melody_ending(score, track)  # may well rest: leads often sit out outros


def test_lofi_swings_offbeat_eighths():
    _, _, score = _song("lofi")
    hats = _track(score, "hat_closed").notes
    offsets = {round(n.start % 1, 4) for n in hats}
    assert round(0.5 + GENRES["lofi"].swing / 6, 4) in offsets  # the "and" lands late
    assert 0.5 not in offsets
    keys = {round(n.start % 4, 2) for n in _track(score, "keys").notes}
    assert round(2.5 + GENRES["lofi"].swing / 6, 2) in keys  # comping swings too


def test_energy_raises_drum_velocity_and_density():
    def drums(energy):
        _, _, score = _song("house", seed=9, energy=energy)
        notes = [n for t in score.tracks if t.spec.role in DRUMS for n in t.notes]
        return mean(n.vel for n in notes), len(notes) / score.total_beats

    (calm_vel, calm_density), (loud_vel, loud_density) = drums(0.1), drums(0.9)
    assert loud_vel > calm_vel
    assert loud_density > calm_density


def test_melody_never_trills():
    for genre in ("house", "trap", "dnb", "synthwave", "lofi"):
        for seed in range(12):
            _, _, score = _song(genre, seed=seed)
            for track in score.tracks:
                if track.spec.role not in ("lead", "pluck"):
                    continue
                p = [n.pitch for n in track.notes]
                assert not any(p[i] == p[i + 2] and p[i + 1] == p[i + 3] != p[i]
                               for i in range(len(p) - 3)), (genre, seed)


@pytest.mark.parametrize("genre", list(GENRES))
def test_every_tempo_and_edge_duration_stays_on_the_grid(genre):
    lo, hi = GENRES[genre].bpm_range
    for bpm in range(lo, hi + 1):
        for seconds in [*range(60, 71), 90, 120, 150, *range(175, 181)]:
            for seed in (0, 1):
                brief = merge_parts([BriefPart({"genre": genre, "bpm": bpm}, "text")],
                                    seconds, seed)
                sections = plan_procedural(brief).sections
                label = (bpm, seconds, seed, [(s.name, s.bars) for s in sections])
                assert sum(s.bars for s in sections) == target_bars(seconds, bpm), label
                assert sections[-1].name == "ending", label
                assert all(s.bars % 4 == 0 for s in sections[:-1]), label
                assert split_roman(sections[-1].chords[-1])[0] in ("i", "I"), label


def test_lead_notes_never_overlap():
    for genre in ("lofi", "house", "synthwave"):
        for seed in range(10):
            _, _, score = _song(genre, seed=seed)
            notes = sorted(_track(score, "lead").notes, key=lambda n: n.start)
            for a, b in zip(notes, notes[1:]):
                assert a.start + a.dur <= b.start + 1e-6, (genre, seed, a, b)


def test_ending_fades_from_where_the_song_left_off():
    brief = merge_parts([BriefPart({"genre": "lofi"}, "text")], 90, 3)  # a fade-out genre
    plan = plan_procedural(brief)
    ending = {a.track: a for a in plan.automations if a.section == "ending"}
    outro = {a.track: a.end for a in plan.automations if a.section == "outro" and a.param == "gain"}
    assert ending and outro
    for track, auto in ending.items():
        assert (auto.param, auto.end) == ("gain", 0.0)
        assert auto.start == outro.get(track, 0.85)  # picks up the outro's level (about -6 dB)
    assert set(outro.values()) == {0.85}  # the outro fades by about 6 dB, not 20

    no_outro = [s for s in plan.sections if s.name != "outro"]
    starts = {a.start for a in _automations(no_outro, plan.tracks, GENRES["lofi"], 0.5)
              if a.section == "ending"}
    assert starts == {1.0}  # nothing faded before it: start from full level


def test_a_lead_playing_into_the_ending_holds_the_tonic():
    for genre in ("house", "synthwave", "lofi", "dnb"):
        brief = merge_parts([BriefPart({"genre": genre}, "text")], 90, 3)
        plan = plan_procedural(brief)
        outro = plan.sections[-2]
        assert outro.name == "outro" and "lead" not in outro.tracks
        outro.tracks.append("lead")  # as a plan from Claude might
        score = expand_plan(plan, brief)
        assert "lead" in score.sections[-1].tracks
        held = _check_melody_ending(score, _track(score, "lead"))
        assert len(held) == 1 and held[0].dur == score.sections[-1].bars * BEATS_PER_BAR


def test_a_lead_resting_in_the_outro_stays_silent_in_the_ending():
    for genre in ("house", "synthwave", "lofi", "dnb", "trap"):
        _, _, score = _song(genre, seed=3)
        melody = next(t for t in score.tracks if t.spec.role in ("lead", "pluck"))
        assert melody.spec.id not in score.sections[-2].tracks  # resting in the outro
        assert melody.spec.id not in score.sections[-1].tracks
        assert _check_melody_ending(score, melody) == []
        assert melody.notes  # it did play earlier


def test_a_preset_name_plays_its_role():  # R41
    brief = merge_parts([BriefPart({"genre": "house", "instruments": ["fm_epiano"]}, "text")],
                        90, 1)
    plan = plan_procedural(brief)
    keys = [t for t in plan.tracks if t.preset == "fm_epiano"]
    assert [t.role for t in keys] == ["keys"]
    # house has no keys of its own: the defaults stay and the electric piano joins them
    assert {t.id for t in GENRES["house"].default_tracks} <= {t.id for t in plan.tracks}
    score = expand_plan(plan, brief)
    assert next(t for t in score.tracks if t.spec.preset == "fm_epiano").notes
    assert brief.notes == []


def test_a_preset_replaces_the_default_of_its_role():
    brief = merge_parts([BriefPart({"genre": "house", "instruments": ["square_lead"]}, "text")],
                        90, 1)
    leads = [t for t in plan_procedural(brief).tracks if t.role == "lead"]
    assert [(t.id, t.preset) for t in leads] == [("lead", "square_lead")]


def test_ids_select_tracks_and_unknown_instruments_are_noted():
    brief = merge_parts([BriefPart({"genre": "lofi", "instruments": ["kick", "bass", "banjo",
                                                                     "warm_pad"]}, "text")],
                        90, 1)
    plan = plan_procedural(brief)
    assert [(t.role, t.preset) for t in plan.tracks] == [
        ("kick", "kick_lofi"), ("bass", "sub_bass"), ("pad", "warm_pad"),
        ("lead", "ks_guitar")]  # the melody lead lofi adds when no melodic track is left
    assert brief.notes == ["instrument 'banjo' ignored: not a preset or one of the lofi tracks"]
    plan_procedural(brief)
    assert len(brief.notes) == 1  # planning again does not repeat the note


@pytest.mark.parametrize("genre, preset, role", [("lofi", "clap", "clap"),
                                                 ("dnb", "hat_open", "hat_open"),
                                                 ("ambient", "kick_808", "kick")])
def test_a_drum_preset_the_genre_has_no_part_for_is_noted(genre, preset, role):  # R41b
    brief = merge_parts([BriefPart({"genre": genre, "instruments": [preset, "warm_pad"]},
                                   "text")], 90, 1)
    plan = plan_procedural(brief)
    assert role not in {t.role for t in plan.tracks}
    assert brief.notes == [f"instrument {preset!r} ignored: {genre} has no {role} part"]
    assert any(t.preset == "warm_pad" for t in plan.tracks)  # the rest of the list still counts


def test_a_drum_preset_of_a_part_the_genre_has_replaces_it():
    brief = merge_parts([BriefPart({"genre": "house", "instruments": ["kick_808"]}, "text")],
                        90, 1)
    score = expand_plan(plan_procedural(brief), brief)
    kick = next(t for t in score.tracks if t.spec.role == "kick")
    assert kick.spec.preset == "kick_808" and kick.notes and brief.notes == []
