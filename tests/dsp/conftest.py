"""Fixtures shared by the DSP tests."""

import numpy as np
import pytest

from app.composer.score import Note
from app.dsp import SR
from app.dsp.presets import PRESETS
from app.render.quality import QUALITY


@pytest.fixture(scope="session")
def rendered_drum_and_bass_mix() -> np.ndarray:
    """10 s at 124 BPM of kick, snare and sub bass, rendered with the lite profile.

    The three tracks are summed to stereo (centred) with no mastering at all.
    """
    bpm, n = 124.0, 10 * SR
    beats = int(10 * bpm / 60)
    quality = QUALITY["lite"]
    kick = PRESETS["kick_house"](quality).render([Note(b, 0.5, 36, 1.0) for b in range(beats)], bpm, n)
    snare = PRESETS["snare_tight"](quality).render([Note(b, 0.5, 38, 0.9) for b in range(1, beats, 2)], bpm, n)
    bass = PRESETS["sub_bass"](quality).render(
        [Note(b + 0.5, 0.75, 36 + 7 * ((b // 4) % 2), 0.8) for b in range(0, beats, 2)], bpm, n)
    mono = kick + snare + bass
    return np.stack([mono, mono], axis=1).astype(np.float32)
