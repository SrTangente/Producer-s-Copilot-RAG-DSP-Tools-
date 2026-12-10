import shutil
import tracemalloc

import numpy as np
import pytest
import soundfile as sf

from app.composer.brief import BriefPart, merge_parts
from app.composer.procedural import expand_plan, plan_procedural
from app.composer.score import Automation, Note, Score, ScoreTrack, SectionPlan
from app.composer.genres import TrackSpec
from app.composer.theory import Key
from app.dsp import SR
from app.dsp import master as master_module
from app.dsp.master import measure
from app.render import renderer as renderer_module
from app.dsp.presets import PRESET_META
from app.render.quality import QUALITY
from app.render.renderer import DSPRenderer, automation_curve, encode_mp3, tail_seconds
from tests.dsp.helpers import rms
from tests.render.conftest import kick_onsets, make_score


def test_render_short_song(tmp_path):
    brief = merge_parts([BriefPart({"genre": "house"}, "text")], 60, seed=2)
    score = expand_plan(plan_procedural(brief), brief)
    stages = []
    res = DSPRenderer(QUALITY["lite"]).render(score, tmp_path, lambda s, f: stages.append(s))
    info = sf.info(res.mix_wav)
    assert info.samplerate == 44100 and info.channels == 2 and abs(info.duration - 60) < 3
    assert res.mix_mp3.stat().st_size > 100_000
    assert set(res.stems) == {t.spec.id for t in score.tracks}
    assert res.report["master"]["after"]["lufs_i"] == pytest.approx(-14, abs=0.5)
    assert res.report["master"]["after"]["true_peak_dbfs"] <= -1.0
    assert stages[0].startswith("rendering:kick") and stages[-1] == "encoding"


def test_ambient_target(tmp_path):
    b = merge_parts([BriefPart({"genre": "ambient"}, "text")], 60, seed=4)
    res = DSPRenderer(QUALITY["lite"]).render(expand_plan(plan_procedural(b), b), tmp_path, lambda *_: None)
    assert res.report["master"]["after"]["lufs_i"] == pytest.approx(-16, abs=0.5)


@pytest.mark.parametrize("genre", ["dnb", "trap"])
def test_lite_master_lands_in_heavily_limited_genres(tmp_path, genre):
    """Mixes the master must limit hard, at the lite profile's x2 oversampling."""
    res = DSPRenderer(QUALITY["lite"]).render(make_score(genre), tmp_path, lambda *_: None)
    after = res.report["master"]["after"]
    assert after["lufs_i"] == pytest.approx(-14, abs=0.5) and after["true_peak_dbfs"] <= -1.0
    assert "warning" not in res.report["master"]


def test_kick_ducks_bass(tmp_path, house_score):
    res = DSPRenderer(QUALITY["lite"]).render(house_score, tmp_path, lambda *_: None)
    bass, kick = sf.read(res.stems["bass"])[0], sf.read(res.stems["kick"])[0]
    assert rms(bass[kick_onsets(kick) + 200]) < 0.6 * rms(bass)


def test_files_report_and_progress(tmp_path, house_score):
    calls = []
    res = DSPRenderer(QUALITY["lite"]).render(house_score, tmp_path, lambda s, f: calls.append((s, f)))
    mix = sf.info(res.mix_wav)
    assert mix.subtype == "PCM_16"
    pre = sf.info(res.premaster_flac)
    assert (pre.format, pre.channels, pre.frames) == ("FLAC", 2, mix.frames)
    for path in res.stems.values():
        stem = sf.info(path)
        assert (stem.format, stem.subtype, stem.channels, stem.frames) == ("FLAC", "PCM_16", 1, mix.frames)
        assert path.parent.is_relative_to(tmp_path)
    report = res.report
    assert report["quality"] == "lite" and report["render_seconds"] > 0
    assert [s["id"] for s in report["stems"]][0] == "kick"
    assert {s["id"] for s in report["stems"]} == set(res.stems)
    for entry in report["stems"]:
        assert set(entry) >= {"id", "role", "preset", "peak_db"}
        assert -60 < entry["peak_db"] < 0  # staged: nothing silent, nothing clipping
    stages = [s for s, _ in calls]
    track_stages = [s for s in stages if s.startswith("rendering:")]
    assert len(track_stages) == len(house_score.tracks)
    assert stages[len(track_stages):] == ["mixing", "mastering", "encoding"]
    fractions = [f for _, f in calls]
    assert fractions == sorted(fractions) and 0 <= fractions[0] and fractions[-1] <= 1


def test_render_stays_lean(tmp_path, house_score):
    """Peak traced allocation stays within the streaming layout: the stereo mix, the
    mono reverb and delay buses, at most three stem-sized buffers and 40 MB of scratch."""
    renderer = DSPRenderer(QUALITY["lite"])
    tracemalloc.start()
    try:
        res = renderer.render(house_score, tmp_path, lambda *_: None)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    frames = sf.info(res.mix_wav).frames
    stem = frames * 4  # one mono float32 track
    mix, rev_bus, dly_bus = 2 * stem, stem, stem
    assert peak < mix + rev_bus + dly_bus + 3 * stem + 40 * 2**20


def test_automation_curve_ramps_every_occurrence_of_its_section():
    sections = [SectionPlan("a", 1, 0.5, ["i"], []), SectionPlan("b", 2, 0.5, ["i"], []),
                SectionPlan("a", 1, 0.5, ["i"], [])]
    score = Score(60.0, Key.parse("A minor"), sections, [], [
        Automation("pad", "cutoff", "a", 0.0, 1.0), Automation("pad", "gain", "b", 1.0, 0.5)],
        [], 16.0)
    n = 17 * SR  # one extra second of tail
    cutoff = automation_curve(score, "pad", "cutoff", n, default=1.0)
    bar = 4 * SR  # one bar at 60 BPM
    assert cutoff.dtype == np.float32 and cutoff.shape == (n,)
    assert cutoff[0] == 0.0 and cutoff[bar - 1] == pytest.approx(1.0, abs=1e-4)
    assert np.all(cutoff[bar:3 * bar] == 1.0)
    assert cutoff[3 * bar] == 0.0 and cutoff[4 * bar - 1] == pytest.approx(1.0, abs=1e-4)
    assert np.all(cutoff[4 * bar:] == 1.0)
    assert automation_curve(score, "pad", "reverb_send", n, default=0.3) is None
    assert automation_curve(score, "lead", "cutoff", n, default=1.0) is None
    gain = automation_curve(score, "pad", "gain", n, default=1.0)
    assert np.all(gain[:bar] == 1.0)  # before the first automation: the default
    assert gain[bar] == 1.0 and gain[3 * bar - 1] == pytest.approx(0.5, abs=1e-4)
    assert np.all(gain[3 * bar:] == pytest.approx(0.5, abs=1e-4))  # held after it, tail included


def test_automation_holds_its_end_value_until_the_next_one_starts():
    sections = [SectionPlan(name, 1, 0.5, ["i"], []) for name in ("intro", "drop", "outro", "ending")]
    score = Score(60.0, Key.parse("A minor"), sections, [], [
        Automation("pad", "cutoff", "intro", 0.2, 0.8), Automation("pad", "cutoff", "outro", 0.8, 0.2),
        Automation("pad", "reverb_send", "drop", 0.3, 0.7)], [], 16.0)
    bar, n = 4 * SR, 17 * SR
    cutoff = automation_curve(score, "pad", "cutoff", n, default=1.0)
    assert np.all(cutoff[bar:2 * bar] == pytest.approx(0.8, abs=1e-4))  # drop holds the intro's end
    assert np.all(cutoff[3 * bar:] == pytest.approx(0.2, abs=1e-4))  # ending and tail hold the outro's end
    send = automation_curve(score, "pad", "reverb_send", n, default=0.35)
    assert np.all(send[:bar] == pytest.approx(0.35)) and np.all(send[2 * bar:] == pytest.approx(0.7, abs=1e-4))


def test_pad_does_not_jump_back_to_bright_after_the_outro(tmp_path, house_score):
    """The outro sweeps the pad's cutoff down to 0.2; the ending must not reopen it.

    The ending's own fade (gain 1 -> 0, about -10 dB per second here) is left out so
    the 0.5 s windows compare brightness, not that intended fade.
    """
    house_score.automations = [a for a in house_score.automations
                               if not (a.section == "ending" and a.param == "gain")]
    res = DSPRenderer(QUALITY["lite"]).render(house_score, tmp_path, lambda *_: None)
    pad = sf.read(res.stems["pad"])[0]
    start = 0
    for sec in house_score.sections:
        if sec.name == "ending":
            break
        start += sec.bars * 4
    seam = round(start * 60 / house_score.bpm * SR)
    half = SR // 2
    jump = 20 * np.log10(rms(pad[seam:seam + half]) / rms(pad[seam - half:seam]))
    assert abs(jump) < 3.0, jump


def _seam_jump_db(score, stem, section):
    """Level change (dB) of a stem across the start of ``section``, 0.5 s either side."""
    start = 0
    for sec in score.sections:
        if sec.name == section:
            break
        start += sec.bars * 4
    seam, half = round(start * 60 / score.bpm * SR), SR // 2
    return 20 * np.log10(rms(stem[seam:seam + half]) / rms(stem[seam - half:seam]))


def test_pad_never_jumps_up_into_the_ending(tmp_path, house_score):
    """Unmodified score, ending fade included: the ending may only get quieter."""
    res = DSPRenderer(QUALITY["lite"]).render(house_score, tmp_path, lambda *_: None)
    assert _seam_jump_db(house_score, sf.read(res.stems["pad"])[0], "ending") < 3.0


def _energy_score(sections, automations):
    return Score(60.0, Key.parse("A minor"), [SectionPlan(name, 1, energy, ["i"], []) for name, energy in sections],
                 [], automations, [], 4.0 * len(sections))


def test_intro_cutoff_does_not_darken_the_first_drop():
    score = _energy_score([("intro", 0.3), ("drop", 1.0), ("outro", 0.3)],
                          [Automation("pad", "cutoff", "intro", 0.36, 0.82)])
    bar = 4 * SR
    cutoff = automation_curve(score, "pad", "cutoff", 13 * SR, default=1.0)
    assert cutoff[bar - 1] == pytest.approx(0.82, abs=1e-4)
    assert np.all(cutoff[bar:] == 1.0)  # the drop is louder: back to the default, and it stays there


def test_break_reverb_send_does_not_persist_into_the_second_drop():
    score = _energy_score([("drop", 1.0), ("break", 0.4), ("drop", 1.0), ("outro", 0.3), ("ending", 0.3)],
                          [Automation("pad", "reverb_send", "break", 0.3, 0.76)])
    bar = 4 * SR
    send = automation_curve(score, "pad", "reverb_send", 21 * SR, default=0.35)
    assert np.all(send[:bar] == pytest.approx(0.35))
    assert send[2 * bar - 1] == pytest.approx(0.76, abs=1e-4)
    assert np.all(send[2 * bar:] == pytest.approx(0.35))  # second drop, outro, ending and tail


def test_held_value_carries_into_quieter_or_equal_sections_only():
    score = _energy_score([("outro", 0.3), ("ending", 0.3), ("coda", 0.2), ("lift", 0.5), ("fall", 0.1)],
                          [Automation("pad", "cutoff", "outro", 0.8, 0.2)])
    bar = 4 * SR
    cutoff = automation_curve(score, "pad", "cutoff", 21 * SR, default=1.0)
    assert np.all(cutoff[bar:3 * bar] == pytest.approx(0.2, abs=1e-4))  # ending (equal) and coda (quieter)
    assert np.all(cutoff[3 * bar:] == 1.0)  # once a louder section resets it, it stays at the default


@pytest.mark.parametrize("bpm", [60.0, 87.0, 121.0, 176.0])
def test_tail_keeps_the_song_within_three_seconds(bpm):
    half_bar = 0.5 * 4 * 60.0 / bpm  # how far the score can sit from the requested length
    tail = tail_seconds(bpm)
    assert 0.5 <= tail <= 2.0 and half_bar + tail <= 3.0


def test_empty_score_is_refused(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(renderer_module, "master", lambda *a, **k: called.append(1))
    score = Score(120.0, Key.parse("A minor"), [], [ScoreTrack(TrackSpec("kick", "kick", "kick_house"))],
                  [], [], 0.0)
    with pytest.raises(ValueError, match="empty"):
        DSPRenderer(QUALITY["lite"]).render(score, tmp_path, lambda *_: None)
    assert not called


def test_silent_tracks_render_without_error(tmp_path):
    section = SectionPlan("a", 4, 0.5, ["i"], ["pad", "kick"])
    tracks = [ScoreTrack(TrackSpec("pad", "pad", "warm_pad")),
              ScoreTrack(TrackSpec("kick", "kick", "kick_house"), [Note(0.0, 0.5, 36, 1.0)])]
    score = Score(120.0, Key.parse("A minor"), [section], tracks, [], [], 16.0)
    res = DSPRenderer(QUALITY["lite"]).render(score, tmp_path, lambda *_: None)
    assert np.isfinite([s["peak_db"] for s in res.report["stems"]]).all()
    assert np.isfinite(res.report["master"]["after"]["lufs_i"])


def _tone_wav(path, seconds=10.0):
    t = np.arange(int(seconds * SR)) / SR
    y = 0.3 * np.sin(2 * np.pi * 220 * t)
    sf.write(path, np.stack([y, y], axis=1), SR, subtype="PCM_16")
    return path


def test_encode_mp3_at_192_kbps(tmp_path):
    dst = encode_mp3(_tone_wav(tmp_path / "a.wav"), tmp_path / "a.mp3")
    assert sf.info(dst).format == "MP3"
    assert dst.stat().st_size == pytest.approx(192_000 / 8 * 10, rel=0.1)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_encode_mp3_falls_back_to_ffmpeg(tmp_path, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("no mp3 here")

    monkeypatch.setattr(renderer_module, "_encode_with_soundfile", broken)
    dst = encode_mp3(_tone_wav(tmp_path / "a.wav"), tmp_path / "a.mp3")
    assert sf.info(dst).format == "MP3"
    assert dst.stat().st_size == pytest.approx(192_000 / 8 * 10, rel=0.1)


def _gain_fit_residual_db(before, after, win=int(0.001 * SR)):
    """Energy (dB, relative to ``after``) left after fitting ``after`` as ``before`` times one gain
    per 1 ms window. A smooth gain change leaves almost nothing (< -35 dB); waveshaping such as a
    tanh clip leaves its harmonics (> -25 dB)."""
    m = len(before) // win
    a = before[:m * win].astype(np.float64).reshape(m, -1)
    b = after[:m * win].astype(np.float64).reshape(m, -1)
    gain = (a * b).sum(1) / np.maximum((a * a).sum(1), 1e-30)
    residual = b - gain[:, None] * a
    return 10 * np.log10((residual ** 2).sum() / max((b ** 2).sum(), 1e-30))


def test_the_waveshaping_test_tells_gain_from_clipping():
    x = np.sin(2 * np.pi * 110 * np.arange(SR) / SR).astype(np.float32) * np.linspace(0, 1, SR, dtype=np.float32)
    assert _gain_fit_residual_db(x, x * np.linspace(1, 0.5, SR, dtype=np.float32)) < -35
    assert _gain_fit_residual_db(x, 0.3 * np.tanh(x / 0.3)) > -25


@pytest.mark.parametrize("genre", ["house", "lofi", "trap"])
def test_insert_chains_only_waveshape_through_the_presets_saturation(tmp_path, monkeypatch, genre):
    """Level control is gain-based: no stem's peak limiting or ducking leaves a clip residual
    above -30 dB, and the only tanh is ``saturation_db`` on the presets that ask for it."""
    score = make_score(genre)
    current, residuals, saturated = [None], {}, set()
    for name in ("_limit_peaks", "_apply_duck"):
        real = getattr(renderer_module, name)

        def wrapped(x, *args, _real=real, _name=name, **kwargs):
            before = x.copy()
            _real(x, *args, **kwargs)
            residuals[(current[0], _name)] = _gain_fit_residual_db(before, x)

        monkeypatch.setattr(renderer_module, name, wrapped)
    real_saturate = renderer_module._saturate_in_place

    def saturate(x, *args, **kwargs):
        saturated.add(current[0])
        real_saturate(x, *args, **kwargs)

    monkeypatch.setattr(renderer_module, "_saturate_in_place", saturate)
    DSPRenderer(QUALITY["lite"]).render(score, tmp_path, lambda s, _f: current.__setitem__(0, s.split(":", 1)[-1]))
    assert residuals and max(residuals.values()) < -30.0, residuals
    assert saturated == {t.spec.id for t in score.tracks if PRESET_META[t.spec.preset].saturation_db > 0}
    assert not hasattr(renderer_module, "_soft_clip_in_place")


def _loudest_section_balance(score, stems):
    """LU of each stem, and of the sum without the kick, relative to the dry sum, over the last
    occurrence of the score's highest-energy section."""
    spans = renderer_module._section_spans(score)
    top = max(sec.energy for sec in score.sections)
    lo, hi = [span[1:] for sec, span in zip(score.sections, spans) if sec.energy == top][-1]
    parts = {k: v[lo:hi].astype(np.float32) for k, v in stems.items()}
    total = sum(parts.values())

    def lufs(x):
        return measure(np.ascontiguousarray(x[:, None]), detailed=False)["lufs_i"]

    ref = lufs(total)
    roles = {t.spec.id: t.spec.role for t in score.tracks}
    level = {}
    for k, v in parts.items():
        if np.any(v):
            level[roles[k]] = max(level.get(roles[k], -99.0), lufs(v) - ref)
    without_kick = lufs(total - sum(v for k, v in parts.items() if roles[k] == "kick")) - ref
    return level, without_kick


@pytest.mark.parametrize("genre", ["house", "dnb", "trap"])
def test_drums_sit_with_the_bass_in_the_loudest_section(tmp_path, genre):
    score = make_score(genre)
    res = DSPRenderer(QUALITY["lite"]).render(score, tmp_path, lambda *_: None)
    level, without_kick = _loudest_section_balance(score, {k: sf.read(p)[0] for k, p in res.stems.items()})
    backbeat = max(level.get("snare", -99.0), level.get("clap", -99.0))
    assert abs(level["kick"] - level["bass"]) <= 2.0, level
    assert abs(backbeat - level["kick"]) <= 4.0, level
    assert 9.0 <= level["kick"] - level["hat_closed"] <= 15.0, level  # hats audible, under the kick
    assert without_kick <= -1.0, without_kick


@pytest.mark.parametrize("genre,section", [("house", "drop"), ("trap", "hook")])
def test_hat_accents_survive_the_stem_limiter(tmp_path, genre, section):
    """In the last occurrence of the loudest section, each closed-hat hit's 30 ms RMS follows
    its note velocity (r >= 0.5) and the hits' 10 ms peaks still spread >= 1 dB (p90 - p10)."""
    score = make_score(genre)
    res = DSPRenderer(QUALITY["lite"]).render(score, tmp_path, lambda *_: None)
    spans = renderer_module._section_spans(score)
    lo, hi = [span[1:] for sec, span in zip(score.sections, spans) if sec.name == section][-1]
    peak_n, rms_n = int(0.010 * SR), int(0.030 * SR)
    tracks = [t for t in score.tracks if t.spec.role == "hat_closed"]
    assert tracks
    for track in tracks:
        x = sf.read(res.stems[track.spec.id], dtype="float32")[0].astype(np.float64)
        hits = [(renderer_module._beat_to_sample(n.start, score.bpm), n.vel) for n in track.notes]
        hits = [(s, v) for s, v in hits if lo <= s < hi - rms_n]
        assert len(hits) >= 16, len(hits)
        vel = 20 * np.log10([v for _, v in hits])
        level = 20 * np.log10([np.sqrt((x[s:s + rms_n] ** 2).mean()) for s, _ in hits])
        peak = 20 * np.log10([np.abs(x[s:s + peak_n]).max() for s, _ in hits])
        assert np.corrcoef(vel, level)[0, 1] >= 0.5
        assert np.percentile(peak, 90) - np.percentile(peak, 10) >= 1.0


def test_premaster_sits_at_minus_20_lufs_unless_its_peak_says_lower(tmp_path, house_score):
    res = DSPRenderer(QUALITY["lite"]).render(house_score, tmp_path, lambda *_: None)
    pre = sf.read(res.premaster_flac, dtype="float32")[0]
    lufs = measure(pre, detailed=False)["lufs_i"]
    peak_db = 20 * np.log10(np.abs(pre).max())
    assert lufs <= -20.0 + 0.1 and peak_db <= -1.0 + 0.01
    assert lufs >= -20.0 - 0.1 or peak_db >= -1.0 - 0.05  # only the peak guard may lower it


@pytest.mark.parametrize("genre,seed", [(g, seed) for g in ("house", "trap") for seed in (1, 2, 3)])
def test_master_does_not_pump(tmp_path, monkeypatch, genre, seed):
    """Full quality (as the acceptance is measured): 50 ms windows dipping > 2 dB <= 4 %
    (dnb, not tested here, is allowed 8 %) and gain reduction <= 7 dB (5 ms windows).
    Lite reads up to ~0.4 dB more GR than full on trap."""
    captured = {}
    real = master_module.limiter

    def limiter(x, ceiling_dbtp, *args, pre_gain_db=0.0, **kwargs):
        stereo = x.ndim == 2 and x.shape[1] == 2  # the master's pass, not a per-stem limiter
        if stereo:
            captured["in"] = np.array(x, copy=True) * np.float32(10 ** (pre_gain_db / 20))
        y = real(x, ceiling_dbtp, *args, pre_gain_db=pre_gain_db, **kwargs)
        if stereo:
            captured["out"] = np.array(y, copy=True)
        return y

    monkeypatch.setattr(master_module, "limiter", limiter)
    res = DSPRenderer(QUALITY["full"]).render(make_score(genre, seed=seed), tmp_path, lambda *_: None)
    assert "warning" not in res.report["master"]

    def gain_reduction(win):
        m = len(captured["in"]) // win
        a = captured["in"][:m * win].astype(np.float64).reshape(m, -1)
        b = captured["out"][:m * win].astype(np.float64).reshape(m, -1)
        ra, rb = np.sqrt((a ** 2).mean(1)), np.sqrt((b ** 2).mean(1))
        keep = ra > 10 ** (-50 / 20)
        return 20 * np.log10(rb[keep] / ra[keep])

    assert (gain_reduction(int(0.05 * SR)) < -2.0).mean() <= 0.04
    assert gain_reduction(int(0.005 * SR)).min() >= -7.0


def _small_score(tracks, automations=(), genre="house"):
    section = SectionPlan("a", 4, 0.8, ["i"], [t.spec.id for t in tracks])
    return Score(120.0, Key.parse("A minor"), [section], list(tracks), list(automations), [], 16.0, genre=genre)


def _pad_track():
    return ScoreTrack(TrackSpec("pad", "pad", "warm_pad"), [Note(b, 4.0, 57, 0.8) for b in (0, 4, 8, 12)])


def test_reverb_send_automation_raises_the_reverb_bus(tmp_path, monkeypatch):
    energy = []
    real = renderer_module.fdn_reverb

    def reverb(chunk, *args, **kwargs):
        energy.append(float(np.sum(chunk.astype(np.float64) ** 2)))
        return real(chunk, *args, **kwargs)

    monkeypatch.setattr(renderer_module, "fdn_reverb", reverb)
    renderer = DSPRenderer(QUALITY["lite"])
    renderer.render(_small_score([_pad_track()]), tmp_path / "a", lambda *_: None)
    plain, energy[:] = sum(energy), []
    renderer.render(_small_score([_pad_track()], [Automation("pad", "reverb_send", "a", 1.0, 1.0)]),
                    tmp_path / "b", lambda *_: None)
    # the pad's default send is 0.35; an automated send of 1.0 is ~9 dB more into the bus
    assert 10 * np.log10(sum(energy) / plain) == pytest.approx(20 * np.log10(1.0 / 0.35), abs=0.5)


def test_only_tracks_that_ask_for_it_are_ducked(tmp_path):
    kick = ScoreTrack(TrackSpec("kick", "kick", "kick_house"), [Note(b, 0.5, 36, 1.0) for b in range(16)])
    lead = ScoreTrack(TrackSpec("lead", "lead", "saw_lead"), [Note(b, 1.0, 69, 0.8) for b in range(16)])
    with_kick = DSPRenderer(QUALITY["lite"]).render(_small_score([kick, lead, _pad_track()]), tmp_path / "a",
                                                    lambda *_: None)
    without = DSPRenderer(QUALITY["lite"]).render(_small_score([lead, _pad_track()]), tmp_path / "b",
                                                  lambda *_: None)
    lead_a, lead_b = sf.read(with_kick.stems["lead"])[0], sf.read(without.stems["lead"])[0]
    pad_a, pad_b = sf.read(with_kick.stems["pad"])[0], sf.read(without.stems["pad"])[0]
    assert np.array_equal(lead_a, lead_b)  # saw_lead: PresetMeta.duck is False
    assert rms(pad_a - pad_b) > 0.1 * rms(pad_b)  # warm_pad: ducked under the kick
