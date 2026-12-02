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
from app.render import renderer as renderer_module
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
    assert gain[bar] == 1.0 and gain[3 * bar - 1] == pytest.approx(0.5, abs=1e-4)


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
