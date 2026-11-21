from dataclasses import replace
from types import SimpleNamespace

import pytest

from app.composer.brief import BriefPart, merge_parts
from app.composer.genres import GENRES
from app.composer.procedural import expand_plan, plan_procedural
from app.composer.score import BEATS_PER_BAR, validate_plan, validate_score
from app.composer.theory import chord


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
    for low in (plan.sections[0], plan.sections[-1]):  # intro and outro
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
    for note in _track(score, "bass").notes:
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
