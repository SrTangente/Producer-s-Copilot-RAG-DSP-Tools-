"""Tests for the true-peak limiter and the loudness-targeted master."""

import tracemalloc

import numpy as np
import pytest

from app.dsp import SR
from app.dsp.master import limiter, master, measure
from tests.conftest import drum_loop


@pytest.mark.parametrize("target", [-14.0, -16.0])
def test_hits_loudness_and_ceiling(target, rendered_drum_and_bass_mix):
    _, report = master(rendered_drum_and_bass_mix, target, -1.0, oversample=4)
    assert report["after"]["lufs_i"] == pytest.approx(target, abs=0.5)
    assert report["after"]["true_peak_dbfs"] <= -1.0
    assert report["before"]["lufs_i"] != report["after"]["lufs_i"]
    assert 1 <= report["iterations"] <= 4
    assert "warning" not in report


def _intersample_signal():
    t = np.arange(SR) / SR
    return np.stack([np.sin(2 * np.pi * (SR / 4) * t + np.pi / 4)] * 2, 1).astype(np.float32) * 2


def test_limiter_never_exceeds_ceiling_on_intersample_peaks():
    assert measure(limiter(_intersample_signal(), -1.0))["true_peak_dbfs"] <= -1.0


def test_limiter_ceiling_holds_with_lite_oversampling():
    y = limiter(_intersample_signal(), -1.0, oversample=2)
    assert measure(y)["true_peak_dbfs"] <= -1.0


def test_limiter_leaves_quiet_material_untouched(rendered_drum_and_bass_mix):
    x = 0.1 * rendered_drum_and_bass_mix
    assert limiter(x, -1.0) == pytest.approx(x, abs=1e-6)


def test_limiter_keeps_shape_and_dtype():
    y = limiter(_intersample_signal(), -1.0)
    assert y.shape == (SR, 2) and y.dtype == np.float32


def test_blockwise_limiter_equals_whole_signal():
    x = 3.0 * drum_loop(seconds=12.0, bpm=130)
    whole = limiter(x, -1.0, block_s=1000.0)
    blocks = limiter(x, -1.0, block_s=5.0)
    assert np.max(np.abs(whole - blocks)) < 1e-4
    assert np.max(np.abs(whole)) < 1.0 and np.max(np.abs(whole - x)) > 0.1  # it did limit


def test_limiter_memory_is_a_small_multiple_of_the_input():
    x = np.tile(drum_loop(seconds=10.0) * 3.0, (6, 1))  # 60 s stereo float32
    tracemalloc.start()
    y = limiter(x, -1.0)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert y.shape == x.shape
    assert peak < 3 * x.nbytes


def test_quiet_input_is_raised():
    x = 0.01 * drum_loop(seconds=10)
    assert master(x, -14, -1, 4)[1]["after"]["lufs_i"] == pytest.approx(-14, abs=0.5)


def test_unreachable_target_returns_best_attempt_with_warning(rendered_drum_and_bass_mix):
    y, report = master(rendered_drum_and_bass_mix, -4.0, -1.0, oversample=4)
    assert "warning" in report and isinstance(report["warning"], str)
    assert report["iterations"] == 4
    assert report["after"]["true_peak_dbfs"] <= -1.0
    assert y.shape == rendered_drum_and_bass_mix.shape


def test_silence_does_not_raise():
    y, report = master(np.zeros((SR, 2), np.float32), -14, -1, 4)
    assert not np.any(y) and "warning" in report


def test_measure_reports_loudness_peak_range_short_term_and_bands(rendered_drum_and_bass_mix):
    m = measure(rendered_drum_and_bass_mix)
    assert set(m) == {"lufs_i", "true_peak_dbfs", "lra", "short_term", "bands"}
    assert set(m["bands"]) == {"sub", "low", "low_mid", "high_mid", "high"}
    assert len(m["short_term"]) == 8  # 3 s windows every second over 10 s
    assert all(isinstance(v, float) and v >= -70.0 for v in m["short_term"])
    assert m["true_peak_dbfs"] >= 20 * np.log10(np.max(np.abs(rendered_drum_and_bass_mix))) - 1e-6


def test_measure_of_silence_reports_floor():
    m = measure(np.zeros((5 * SR, 2), np.float32))
    assert m["lufs_i"] == -70.0 and set(m["short_term"]) == {-70.0}
