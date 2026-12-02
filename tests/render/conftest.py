"""Fixtures and helpers shared by the render tests."""

import numpy as np
import pytest

from app.composer.brief import BriefPart, merge_parts
from app.composer.procedural import expand_plan, plan_procedural
from app.composer.score import Score
from app.dsp import SR


def make_score(genre: str, seconds: int = 60, seed: int = 2) -> Score:
    """A procedural score for one genre, as the pipeline would build it."""
    brief = merge_parts([BriefPart({"genre": genre}, "text")], seconds, seed=seed)
    return expand_plan(plan_procedural(brief), brief)


@pytest.fixture
def house_score() -> Score:
    """60 s of procedural house (kick, clap, hats, ducked pluck bass and pad, lead)."""
    return make_score("house")


def kick_onsets(kick: np.ndarray, threshold: float = 0.3, min_gap_s: float = 0.1) -> np.ndarray:
    """Sample indices where the kick crosses ``threshold`` x its peak after being below it.

    Crossings closer than ``min_gap_s`` to the previous onset are ignored, and onsets
    too close to the end to index ``onset + 200`` are dropped.
    """
    loud = np.abs(kick) >= threshold * np.abs(kick).max()
    rising = np.flatnonzero(loud[1:] & ~loud[:-1]) + 1
    onsets: list[int] = []
    for i in rising:
        if not onsets or i - onsets[-1] >= min_gap_s * SR:
            onsets.append(int(i))
    out = np.array(onsets, np.int64)
    return out[out + 200 < len(kick)]
