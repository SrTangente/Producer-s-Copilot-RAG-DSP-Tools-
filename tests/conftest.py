from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

SR = 44100


def _write(path, y, sr=SR):
    sf.write(path, y, sr)
    return str(path)


@pytest.fixture
def make_wav(tmp_path):
    """Write a numpy array to a wav file and return its path."""
    counter = {"n": 0}

    def _make(y, sr=SR, name=None):
        counter["n"] += 1
        return _write(tmp_path / (name or f"clip{counter['n']}.wav"), y, sr)

    return _make


def drum_loop(seconds=8.0, bpm=120, sr=SR, gain=0.5, seed=0):
    """Kick on every beat plus a hat on the off-beat and a bass tone, stereo."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    y = 0.15 * np.sin(2 * np.pi * 55 * t)  # bass drone
    beat = int(sr * 60 / bpm)
    kick_len = int(0.12 * sr)
    kt = np.arange(kick_len) / sr
    kick = np.sin(2 * np.pi * (50 + 100 * np.exp(-kt * 40)) * kt) * np.exp(-kt * 25)
    hat = rng.standard_normal(int(0.03 * sr)) * np.exp(-np.arange(int(0.03 * sr)) / (0.005 * sr))
    for start in range(0, n - kick_len, beat):
        y[start:start + kick_len] += kick
        off = start + beat // 2
        if off + len(hat) < n:
            y[off:off + len(hat)] += 0.3 * hat
    y = gain * y / np.max(np.abs(y))
    left = y
    right = 0.9 * y + 0.05 * rng.standard_normal(n) * gain
    return np.stack([left, right], axis=1).astype(np.float32)


class FastFakeRenderer:
    """Stands in for DSPRenderer: silence as long as the score, and a minimal report."""

    def render(self, score, out_dir, progress):
        # imported here so the tests that need no renderer do not load the DSP
        from app.render.renderer import RenderResult, encode_mp3  # pylint: disable=C0415

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        progress("rendering:all", 0.0)
        silence = np.zeros((int(score.total_beats * 60.0 / score.bpm * SR), 2), np.float32)
        mix_wav = out_dir / "mix.wav"
        sf.write(mix_wav, silence, SR, subtype="PCM_16")
        premaster = out_dir / "premaster.flac"
        sf.write(premaster, silence, SR, subtype="PCM_16")
        progress("encoding", 0.9)
        mix_mp3 = encode_mp3(mix_wav, out_dir / "mix.mp3")
        report = {"master": {}, "stems": [], "render_seconds": 0.0, "quality": "fake"}
        return RenderResult(mix_wav, mix_mp3, premaster, {}, report)


@pytest.fixture(scope="session")
def kb():
    """The real knowledge base, built once for the session."""
    from app.knowledge import KnowledgeBase  # pylint: disable=import-outside-toplevel

    return KnowledgeBase()


class FailingProducer:
    """Claude with a bad key: every request fails with an authentication error."""

    def __init__(self, error="Claude request failed: authentication"):
        self.error = error
        self.calls = []

    def interpret(self, text, image_path, deadline_s=45):
        from app.composer.agent import LLMError  # pylint: disable=C0415

        self.calls.append("interpret")
        raise LLMError(self.error)

    def produce(self, brief, kb, analysis, deadline_s=150):
        from app.composer.agent import LLMError  # pylint: disable=C0415

        self.calls.append("produce")
        raise LLMError(self.error)
