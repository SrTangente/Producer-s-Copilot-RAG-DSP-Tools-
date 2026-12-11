"""The composition pipeline: inputs -> brief -> plan -> score -> audio files."""

import json
import logging
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from app import pipeline
from app.composer.agent import LLMError
from app.composer.brief import BriefPart
from app.composer.procedural import plan_procedural
from app.pipeline import ComposeInputs, InputError, run_pipeline
from app.render.quality import QUALITY
from app.render.renderer import DSPRenderer
from tests.conftest import SR, FailingProducer, FastFakeRenderer, drum_loop

KEY = "sk-ant-pipeline-secret"


def quiet(*_):
    pass


class FakeProducer:
    """Claude that reads the request as lofi and plans with the procedural planner."""

    def __init__(self, interpret=None, produce=None):
        self.calls = []
        self.deadlines = []
        self._interpret = interpret
        self._produce = produce

    def interpret(self, text, image_path, deadline_s=45):
        self.calls.append(("interpret", text, image_path))
        if self._interpret:
            return self._interpret(text, image_path)
        parts = [BriefPart({"genre": "lofi", "mood": "rainy"}, "text")]
        if image_path is not None:
            parts.append(BriefPart({"brightness": 0.1}, "image"))
        return parts

    def produce(self, brief, kb, analysis, deadline_s=150):
        self.calls.append(("produce", brief.genre, analysis))
        self.deadlines.append(deadline_s)
        if self._produce:
            return self._produce(brief, kb, analysis)
        return plan_procedural(brief, kb)


def factory(producer, keys=None):
    def make(api_key):
        if keys is not None:
            keys.append(api_key)
        return producer
    return make


@pytest.fixture
def slow_ambient_wav(tmp_path):
    """A quiet, slow (70 BPM) loop: it suggests a calm tempo and low energy."""
    path = tmp_path / "slow_ambient.wav"
    sf.write(path, drum_loop(seconds=8, bpm=70, gain=0.05), SR)
    return path


@pytest.fixture
def hum_wav(tmp_path):
    path = tmp_path / "hum.wav"
    sf.write(path, np.zeros(SR, np.float32), SR)  # silence: no clear pitch
    return path


def test_pipeline_without_key(tmp_path, kb):
    stages = []
    out = run_pipeline(ComposeInputs("chill lofi", 60, 1, None, None, None, None), tmp_path,
                       lambda stage, fraction: stages.append((stage, fraction)), kb=kb,
                       renderer=DSPRenderer(QUALITY["lite"]))
    assert out["plan_engine"] == "procedural" and (tmp_path / "score.json").exists()
    assert out["brief"]["genre"] == "lofi" and out["brief"]["provenance"]["genre"] == "text"
    for name in ("score", "report", "brief", "mix_wav", "mix_mp3", "premaster"):
        assert (tmp_path / out["files"][name]).is_file()
    assert out["files"]["stems"] and all((tmp_path / f).is_file()
                                         for f in out["files"]["stems"].values())
    assert json.loads((tmp_path / "brief.json").read_text()) == out["brief"]
    assert json.loads((tmp_path / "report.json").read_text()) == out["report"]
    assert out["report"]["quality"] == "lite"
    names = [s for s, _ in stages]
    assert names[0] == "understanding" and "composing" in names and names[-1] == "done"
    assert any(s.startswith("rendering:") for s in names)
    fractions = [f for _, f in stages]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    assert set(out["timings"]) == {"understanding", "composing", "rendering", "total"}


def test_falls_back_when_claude_fails(tmp_path, kb, caplog):  # Review Focus 3
    caplog.set_level(logging.DEBUG)
    inputs = ComposeInputs("", 60, 1, None, None, None, "sk-bad")
    failing = FailingProducer()
    out = run_pipeline(inputs, tmp_path, quiet, kb=kb,
                       producer_factory=lambda key: failing, renderer=FastFakeRenderer())
    assert out["plan_engine"] == "procedural" and "sk-bad" not in json.dumps(out)
    assert any("Claude unavailable" in n for n in out["notes"])
    # R42: a bad key fails every request alike, so Claude is not asked to compose
    assert failing.calls == ["interpret"]
    assert out["notes"] == [
        "Claude unavailable (authentication); used the built-in interpreter and composer"]
    assert inputs.api_key is None
    assert all("sk-bad" not in p.read_text() for p in tmp_path.glob("*.json"))
    assert "sk-bad" not in caplog.text


def test_conflicting_inputs_reported(tmp_path, kb, slow_ambient_wav):  # Review Focus 2
    out = run_pipeline(ComposeInputs("fast house", 60, 1, slow_ambient_wav, None, None, None),
                       tmp_path, quiet, kb=kb, renderer=FastFakeRenderer())
    brief = out["brief"]
    assert brief["genre"] == "house" and brief["provenance"]["genre"] == "text"
    # "fast" sets the energy and wins over the quiet reference; the key only the reference has
    assert brief["energy"] == 0.8 and brief["provenance"]["energy"] == "text"
    assert brief["provenance"]["key"] == "reference"
    assert out["notes"] == brief["notes"]


def test_claude_reads_and_plans_then_the_key_is_dropped(tmp_path, kb):
    producer, keys = FakeProducer(), []
    inputs = ComposeInputs("lluvia", 60, 1, None, None, None, KEY)
    out = run_pipeline(inputs, tmp_path, quiet, kb=kb, producer_factory=factory(producer, keys),
                       renderer=FastFakeRenderer())
    assert keys == [KEY] and inputs.api_key is None
    assert [c[0] for c in producer.calls] == ["interpret", "produce"]
    assert out["plan_engine"] == "claude" and out["notes"] == []
    assert out["brief"]["genre"] == "lofi" and out["brief"]["mood"] == "rainy"
    assert KEY not in json.dumps(out) and KEY not in repr(inputs)


def test_the_key_is_dropped_even_when_composing_crashes(tmp_path, kb):
    def crash(*_):
        raise RuntimeError("boom")

    inputs = ComposeInputs("house", 60, 1, None, None, None, KEY)
    with pytest.raises(RuntimeError):
        run_pipeline(inputs, tmp_path, quiet, kb=kb,
                     producer_factory=factory(FakeProducer(produce=crash)),
                     renderer=FastFakeRenderer())
    assert inputs.api_key is None


def test_reference_tempo_is_the_melody_hint(tmp_path, kb, monkeypatch, slow_ambient_wav,
                                            hum_wav):
    hints = []
    monkeypatch.setattr(pipeline, "reference_part",
                        lambda path: BriefPart({"bpm": 93.0, "key": "D minor"}, "reference"))
    monkeypatch.setattr(pipeline, "melody_part",
                        lambda path, bpm_hint: hints.append(bpm_hint) or BriefPart(
                            {"motif": [(0, 1, 62), (1, 1, 65), (2, 2, 69)]}, "melody"))
    out = run_pipeline(ComposeInputs("synthwave", 60, 1, slow_ambient_wav, hum_wav, None, None),
                       tmp_path, quiet, kb=kb, renderer=FastFakeRenderer())
    assert hints == [93.0]
    assert out["brief"]["provenance"]["motif"] == "melody"
    analysis_fed = FakeProducer()
    run_pipeline(ComposeInputs("synthwave", 60, 1, slow_ambient_wav, hum_wav, None, KEY),
                 tmp_path / "claude", quiet, kb=kb, producer_factory=factory(analysis_fed),
                 renderer=FastFakeRenderer())
    analysis = analysis_fed.calls[-1][2]
    assert analysis["reference"]["bpm"] == 93.0 and analysis["melody"]["motif"]


def test_a_hum_without_pitch_is_noted(tmp_path, kb, hum_wav):
    out = run_pipeline(ComposeInputs("lofi", 60, 1, None, hum_wav, None, None), tmp_path, quiet,
                       kb=kb, renderer=FastFakeRenderer())
    assert "melody ignored: no clear pitch" in out["notes"]
    assert out["brief"]["motif"] is None


@pytest.mark.parametrize("field, message", [("reference", "Could not read the reference file"),
                                            ("melody", "Could not read the melody recording")])
def test_an_unreadable_audio_upload_fails_naming_it(tmp_path, kb, field, message):
    junk = tmp_path / "junk.wav"
    junk.write_bytes(b"not audio at all" * 64)
    inputs = ComposeInputs("lofi", 60, 1, None, None, None, None)
    setattr(inputs, field, junk)
    with pytest.raises(InputError) as info:
        run_pipeline(inputs, tmp_path / "out", quiet, kb=kb, renderer=FastFakeRenderer())
    assert str(info.value) == message


def test_an_unreadable_image_is_ignored(tmp_path, kb):
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image")
    out = run_pipeline(ComposeInputs("house", 60, 1, None, None, junk, None), tmp_path / "a",
                       quiet, kb=kb, renderer=FastFakeRenderer())
    assert "image ignored: not a readable image" in out["notes"]

    def unreadable(text, image):
        if image is not None:
            raise ValueError("The file is not a readable image.")
        return [BriefPart({"genre": "trap"}, "text")]

    producer = FakeProducer(interpret=unreadable)
    out = run_pipeline(ComposeInputs("trap", 60, 1, None, None, junk, KEY), tmp_path / "b", quiet,
                       kb=kb, producer_factory=factory(producer), renderer=FastFakeRenderer())
    assert "image ignored: not a readable image" in out["notes"]
    assert [c[2] for c in producer.calls if c[0] == "interpret"] == [junk, None]
    assert out["plan_engine"] == "claude" and out["brief"]["genre"] == "trap"


def test_an_image_too_large_for_claude_is_ignored(tmp_path, kb):
    picture = tmp_path / "big.png"
    Image.new("RGB", (8, 8), (200, 30, 30)).save(picture)

    def too_large(text, image):
        if image is not None:
            raise LLMError("image too large")
        return [BriefPart({"genre": "dnb"}, "text")]

    producer = FakeProducer(interpret=too_large)
    out = run_pipeline(ComposeInputs("dnb", 60, 1, None, None, picture, KEY), tmp_path / "out",
                       quiet, kb=kb, producer_factory=factory(producer),
                       renderer=FastFakeRenderer())
    assert out["notes"] == ["image ignored: too large"]
    assert out["brief"]["genre"] == "dnb" and out["plan_engine"] == "claude"


def test_files_are_relative_to_the_output_dir(tmp_path, kb):
    out = run_pipeline(ComposeInputs("ambient", 60, 4, None, None, None, None), tmp_path, quiet,
                       kb=kb, renderer=FastFakeRenderer())
    assert out["files"] == {"mix_wav": "mix.wav", "mix_mp3": "mix.mp3",
                            "premaster": "premaster.flac", "stems": {}, "score": "score.json",
                            "report": "report.json", "brief": "brief.json"}
    score = json.loads((tmp_path / "score.json").read_text())
    seconds = score["total_beats"] * 60 / score["bpm"]
    assert sf.info(tmp_path / "mix.wav").duration == pytest.approx(seconds, abs=0.01)


def test_inputs_repr_hides_the_key():
    inputs = ComposeInputs("x", 90, 1, None, None, Path("a.png"), KEY)
    assert KEY not in repr(inputs) and "a.png" in repr(inputs)
    assert "api_key=None" in repr(ComposeInputs("x", 90, 1, None, None, None, None))


@pytest.mark.parametrize("category", ["schema mismatch", "max_tokens", "refusal", "bad request"])
def test_a_content_failure_in_reading_still_lets_claude_compose(tmp_path, kb, category):  # R42
    def unreadable(text, image):
        raise LLMError(f"Claude request failed: {category}")

    producer = FakeProducer(interpret=unreadable)
    out = run_pipeline(ComposeInputs("house", 60, 1, None, None, None, KEY), tmp_path, quiet,
                       kb=kb, producer_factory=factory(producer), renderer=FastFakeRenderer())
    assert [c[0] for c in producer.calls] == ["interpret", "produce"]
    assert out["plan_engine"] == "claude" and out["brief"]["genre"] == "house"
    assert out["notes"] == [f"Claude unavailable ({category}); used the built-in interpreter"]


@pytest.mark.parametrize("category", ["timeout", "credit balance", "connection", "server error"])
def test_a_fatal_failure_in_reading_skips_composing(tmp_path, kb, category):  # R42
    failing = FailingProducer(f"Claude request failed: {category}")
    out = run_pipeline(ComposeInputs("house", 60, 1, None, None, None, KEY), tmp_path, quiet,
                       kb=kb, producer_factory=lambda key: failing, renderer=FastFakeRenderer())
    assert failing.calls == ["interpret"] and out["plan_engine"] == "procedural"
    assert out["notes"] == [f"Claude unavailable ({category}); used the built-in interpreter "
                            "and composer"]


def test_composing_gets_what_is_left_of_the_claude_budget(tmp_path, kb, monkeypatch):  # R42
    now = [0.0]
    monkeypatch.setattr(pipeline, "_clock", lambda: now[0])

    def slow_reading(seconds):
        def read(text, image):
            now[0] += seconds
            return [BriefPart({"genre": "lofi"}, "text")]
        return read

    deadlines = []
    for spent in (10.0, 200.0, 300.0):
        producer = FakeProducer(interpret=slow_reading(spent))
        run_pipeline(ComposeInputs("lofi", 60, 1, None, None, None, KEY), tmp_path / str(spent),
                     quiet, kb=kb, producer_factory=factory(producer), renderer=FastFakeRenderer())
        deadlines += producer.deadlines
        now[0] = 0.0
    assert deadlines == [150.0, 70.0, 0.0]
