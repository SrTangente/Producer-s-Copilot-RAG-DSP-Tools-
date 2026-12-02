"""Tests for the effects: EQ, compressor, saturation, delay, FDN reverb, ducking."""

import tracemalloc

import numpy as np
import pytest

from app.dsp import SR
from app.dsp.core import biquad, osc
from app.dsp.effects import compressor, delay, duck_envelope, eq, fdn_reverb, saturate
from tests.dsp.helpers import band_db, rms, rt60


def test_compressor_reduces_loud_part():
    x = np.concatenate([0.05 * osc("sine", 200, SR), 0.8 * osc("sine", 200, SR)])
    y = compressor(x, threshold_db=-20, ratio=4, attack_ms=5, release_ms=100)
    gain_loud = rms(y[SR + SR // 2:]) / rms(x[SR + SR // 2:])
    assert 20 * np.log10(gain_loud) == pytest.approx(-(20 * np.log10(0.8 / np.sqrt(2)) + 20) * 0.75, abs=1.5)
    assert rms(y[: SR // 2]) == pytest.approx(rms(x[: SR // 2]), rel=0.05)


def test_compressor_stereo_linked_keeps_shape_dtype_and_balance():
    mono = 0.8 * osc("sine", 200, SR)
    x = np.stack([mono, 0.1 * mono], axis=1)
    y = compressor(x, threshold_db=-20, ratio=4, attack_ms=5, release_ms=100)
    assert y.shape == x.shape and y.dtype == np.float32
    tail = slice(SR // 2, None)
    # linked detection: both channels get the same gain, so the ratio between them is kept
    assert rms(y[tail, 1]) / rms(y[tail, 0]) == pytest.approx(0.1, rel=0.02)


def test_compressor_makeup_and_sidechain():
    x = 0.05 * osc("sine", 200, SR)
    loud = 0.9 * osc("sine", 100, SR)
    plain = compressor(x, -20, 4, 5, 100)
    keyed = compressor(x, -20, 4, 5, 100, sidechain=loud)
    assert rms(keyed[SR // 2:]) < 0.5 * rms(plain[SR // 2:])
    made_up = compressor(x, -20, 4, 5, 100, makeup_db=6)
    assert rms(made_up[SR // 2:]) / rms(plain[SR // 2:]) == pytest.approx(2.0, rel=0.03)


def test_saturate_keeps_level_and_adds_harmonics():
    x = 0.1 * osc("sine", 440, SR)
    for drive in (6, 12, 18):
        y = saturate(x, drive_db=drive, mix=1.0)
        assert y.dtype == np.float32 and y.shape == x.shape
        assert 20 * np.log10(rms(y) / rms(x)) == pytest.approx(0, abs=1.0)
    y = saturate(x, 18, 1.0)
    assert band_db(y, 1300, 1400) > band_db(x, 1300, 1400) + 40
    assert np.allclose(saturate(x, 18, 0.0), x, atol=1e-6)


def test_eq_boost_and_dtype():
    n = SR
    x = np.random.default_rng(1).standard_normal((n, 2)).astype(np.float32) * 0.1
    y = eq(x, [("peak", 1000.0, 12.0, 2.0)])
    assert y.dtype == np.float32 and y.shape == x.shape
    assert band_db(y[:, 0], 900, 1100) - band_db(x[:, 0], 900, 1100) == pytest.approx(12, abs=1.5)
    assert band_db(y[:, 0], 5000, 6000) == pytest.approx(band_db(x[:, 0], 5000, 6000), abs=0.5)
    assert np.array_equal(eq(x, []), x)
    both = eq(x[:, 0].copy(), [("hp", 5000.0, 0.0, 0.707), ("lp", 8000.0, 0.0, 0.707)])
    assert both.shape == (n,) and band_db(both, 50, 200) < band_db(x[:, 0], 50, 200) - 40
    assert biquad("peak", 1000.0, 12.0, 2.0).shape == (1, 6)


def test_reverb_rt60():
    imp = np.zeros((3 * SR, 2), np.float32)
    imp[0] = 1
    wet = fdn_reverb(imp, decay_s=2.0, predelay_ms=0, damping=0.0, size=1.0, n_lines=8)
    assert rt60(wet[:, 0]) == pytest.approx(2.0, rel=0.15)


def test_reverb_stable_and_finite():
    x = np.random.default_rng(0).standard_normal((5 * SR, 2)).astype(np.float32)
    assert np.isfinite(fdn_reverb(x, 8.0, 20, 0.5, 1.0, 4)).all()


def test_reverb_shape_dtype_predelay_and_decorrelated_channels():
    imp = np.zeros((SR, 2), np.float32)
    imp[0] = 1
    wet = fdn_reverb(imp, 1.5, 50, 0.3, 1.0, 8)
    assert wet.shape == imp.shape and wet.dtype == np.float32
    first = int(np.argmax(np.abs(wet).max(axis=1) > 0))
    assert first >= int(0.050 * SR)
    assert abs(np.corrcoef(wet[:, 0], wet[:, 1])[0, 1]) < 0.3


def test_reverb_damping_darkens_tail():
    imp = np.zeros((2 * SR, 2), np.float32)
    imp[0] = 1
    bright = fdn_reverb(imp, 2.0, 0, 0.0, 1.0, 8)[:, 0]
    dark = fdn_reverb(imp, 2.0, 0, 0.8, 1.0, 8)[:, 0]
    assert band_db(dark, 8000, 12000) < band_db(bright, 8000, 12000) - 6


def test_reverb_rejects_bad_line_count_and_shape():
    x = np.zeros((1000, 2), np.float32)
    for bad in (3, 6, 0):
        with pytest.raises(ValueError):
            fdn_reverb(x, 2.0, 0, 0.0, 1.0, bad)
    with pytest.raises(ValueError):
        fdn_reverb(np.zeros(1000, np.float32), 2.0, 0, 0.0, 1.0, 8)


def test_reverb_memory_bounded():
    x = np.zeros((60 * SR, 2), np.float32)
    x[0] = 1
    fdn_reverb(x[:SR], 2.0, 10, 0.3, 1.0, 8)  # warm the JIT outside the measurement
    tracemalloc.start()
    out = fdn_reverb(x, 2.0, 10, 0.3, 1.0, 8)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert out.shape == x.shape
    assert peak < 2.5 * x.nbytes


def test_duck_envelope():
    k = np.zeros(SR, np.float32)
    k[0:2000] = 1
    g = duck_envelope(k, depth_db=8, release_ms=150)
    assert 20 * np.log10(g[1000]) == pytest.approx(-8, abs=1) and g[-1] > 0.98
    assert g.dtype == np.float32 and g.shape == k.shape
    assert g.min() >= 10 ** (-8 / 20) - 1e-6 and g.max() <= 1.0


def test_delay_timing():
    imp = np.zeros((SR, 2), np.float32)
    imp[0] = 1
    y = delay(imp, bpm=120, division=0.25, feedback=0.3, hp=20, lp=20000, ping_pong=False)
    assert np.argmax(np.abs(y[100:, 0])) + 100 == pytest.approx(SR // 8, abs=2)
    assert y.shape == imp.shape and y.dtype == np.float32


def test_delay_ping_pong_alternates_and_feedback_clamped():
    imp = np.zeros((SR, 2), np.float32)
    imp[0] = 1
    d = SR // 8
    y = delay(imp, 120, 0.25, 0.5, 20, 20000, ping_pong=True)
    assert abs(y[d, 0]) > 0.1 and abs(y[d, 1]) < 1e-6
    assert abs(y[2 * d, 1]) > 0.05 and abs(y[2 * d, 0]) < 1e-6
    long = np.zeros((20 * SR, 2), np.float32)
    long[0] = 1
    runaway = delay(long, 120, 0.25, 5.0, 20, 20000)
    assert np.isfinite(runaway).all() and np.abs(runaway[-SR:]).max() < 0.1


def test_duck_envelope_is_independent_of_kick_level():
    k = np.zeros(SR, np.float32)
    k[0:2000] = 0.5
    g = duck_envelope(k, depth_db=8, release_ms=150)
    assert 20 * np.log10(g[1000]) == pytest.approx(-8, abs=1)
    assert g.min() >= 10 ** (-8 / 20) - 1e-6


def test_duck_envelope_silent_kick_is_unity():
    g = duck_envelope(np.zeros(SR, np.float32), depth_db=8, release_ms=150)
    assert g.dtype == np.float32 and g.shape == (SR,) and np.all(g == 1.0)


def _impulse_wet(n_lines: int, decay_s: float = 0.5) -> np.ndarray:
    imp = np.zeros((SR, 2), np.float32)
    imp[0] = 1
    return fdn_reverb(imp, decay_s, 0, 0.0, 1.0, n_lines)


@pytest.mark.parametrize("n_lines", [4, 8])
def test_reverb_input_diffusion_gives_dense_onset(n_lines):
    wet = _impulse_wet(n_lines)
    first_100ms = np.abs(wet[: SR // 10, 0])
    assert (first_100ms > 1e-3 * np.abs(wet).max()).sum() >= 150


@pytest.mark.parametrize("n_lines", [4, 8])
def test_reverb_tail_channels_are_decorrelated(n_lines):
    tail = _impulse_wet(n_lines)[int(0.2 * SR): SR // 2]
    assert abs(np.corrcoef(tail[:, 0], tail[:, 1])[0, 1]) < 0.35


def test_reverb_line_lengths_stay_prime_and_distinct_when_scaled():
    from app.dsp.effects import _is_prime, _line_lengths

    for size in (0.5, 0.83, 1.0, 1.7):
        lengths = _line_lengths(8, size)
        assert len(set(lengths.tolist())) == 8 and all(_is_prime(int(v)) for v in lengths)


def test_compressor_in_place_matches_out_of_place():
    x = np.concatenate([0.05 * osc("sine", 200, SR), 0.8 * osc("sine", 200, SR)])
    x = np.stack([x, 0.5 * x], axis=1)
    expected = compressor(x, threshold_db=-20, ratio=4, attack_ms=5, release_ms=100)
    inplace = x.copy()
    assert compressor(inplace, threshold_db=-20, ratio=4, attack_ms=5, release_ms=100, out=inplace) is not None
    assert np.array_equal(inplace, expected)
