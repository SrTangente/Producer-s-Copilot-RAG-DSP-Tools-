import numpy as np
import pytest
from scipy.signal import sosfilt

from app.dsp import SR
from app.dsp.core import adsr, biquad, noise, osc, svf

from .helpers import band_db, gain_db_at, peak_hz


@pytest.mark.parametrize("shape", ["sine", "saw", "square", "triangle"])
def test_pitch(shape):
    assert peak_hz(osc(shape, 440.0, SR)) == pytest.approx(440, abs=1)


@pytest.mark.parametrize("shape", ["sine", "saw", "square", "triangle"])
def test_osc_dtype_range_and_dc(shape):
    x = osc(shape, 440.0, SR)
    assert x.dtype == np.float32 and x.shape == (SR,)
    assert np.abs(x).max() <= 1.05
    assert abs(x.mean()) < 0.02
    assert np.abs(x).max() > 0.9


@pytest.mark.parametrize("shape", ["sine", "saw", "square", "triangle"])
def test_array_freq_matches_scalar(shape):
    a = osc(shape, 440.0, 4096)
    b = osc(shape, np.full(4096, 440.0), 4096)
    assert b.dtype == np.float32
    assert np.allclose(a, b, atol=1e-3)


def test_array_freq_is_phase_continuous():
    f = np.linspace(200.0, 800.0, SR // 2)
    x = osc("sine", f, f.size)
    phase = (np.cumsum(f) - f) / SR  # phase at sample i = sum of f[:i]
    assert np.allclose(x, np.sin(2 * np.pi * phase), atol=2e-3)
    assert np.abs(np.diff(x)).max() < 2 * np.pi * 800 / SR * 1.05


def test_phase_offset():
    x = osc("sine", 100.0, 64, phase=0.25)
    assert x[0] == pytest.approx(1.0, abs=1e-4)


def _alias_db(x, f0):
    """Largest non-harmonic bin (+-3 bins around harmonics masked, bins < 100
    ignored) relative to the spectrum peak, in dB."""
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    keep = np.arange(spec.size) >= 100
    for k in range(1, int(SR / 2 // f0) + 1):
        c = int(round(f0 * k * x.size / SR))
        keep[max(c - 3, 0):c + 4] = False
    return 20 * np.log10(spec[keep].max() / spec.max())


def _naive_saw(f, n):
    ph = (f * np.arange(n) / SR) % 1.0
    return (2 * ph - 1).astype(np.float32)


# (f0, threshold dB): 880 Hz is a typical lead pitch (PolyBLEP measures about
# -37 dB there); 3520 Hz is a stress case (about -27 dB).
ALIAS_CASES = [(3520.0, -25.0), (880.0, -35.0)]


@pytest.mark.parametrize("shape", ["saw", "square"])
@pytest.mark.parametrize("f0,limit", ALIAS_CASES)
def test_aliasing_is_low(shape, f0, limit):
    assert _alias_db(osc(shape, f0, SR), f0) < limit


@pytest.mark.parametrize("f0,limit", ALIAS_CASES)
def test_naive_saw_fails_aliasing_threshold(f0, limit):
    """Sanity check: the thresholds are meaningful, a non-bandlimited saw fails."""
    assert _alias_db(_naive_saw(f0, SR), f0) > limit


@pytest.mark.parametrize("shape,amp", [("saw", 2 / np.pi), ("square", 4 / np.pi)])
def test_no_droop_at_high_pitch(shape, amp):
    """Fundamental within 0.3 dB of the ideal band-limited wave (additive reference)."""
    x = osc(shape, 3520.0, SR)
    win = np.hanning(SR)
    level = np.abs(np.fft.rfft(x * win))[3520]
    ref = amp * win.sum() / 2
    assert abs(20 * np.log10(level / ref)) < 0.3


@pytest.mark.parametrize("shape", ["saw", "square", "triangle"])
@pytest.mark.parametrize("freq", [20000.0, -100.0])
def test_freq_guard(shape, freq):
    x = osc(shape, freq, SR)  # whole second: mean is not biased by a partial period
    assert np.isfinite(x).all() and np.abs(x).max() <= 1.1 and abs(x.mean()) < 0.05
    xa = osc(shape, np.full(SR, freq), SR)
    assert np.isfinite(xa).all() and np.abs(xa).max() <= 1.1 and abs(xa.mean()) < 0.05


def test_triangle_high_pitch_range_and_dc():
    x = osc("triangle", 3520.0, SR)
    assert np.abs(x).max() <= 1.1 and abs(x.mean()) < 0.02


def test_noise_white_and_pink():
    rng = np.random.default_rng(1)
    w = noise(SR * 2, rng, "white")
    p = noise(SR * 2, rng, "pink")
    assert w.dtype == p.dtype == np.float32
    assert w.std() == pytest.approx(1.0, abs=0.1)
    assert p.std() == pytest.approx(1.0, abs=0.15)
    assert noise(SR, np.random.default_rng(9), "pink").std() == pytest.approx(1.0, abs=0.15)
    # pink: ~ -3 dB/octave, so low octave carries more power than high octave
    assert band_db(p, 100, 200) - band_db(p, 6400, 12800) > 15
    assert abs(band_db(w, 100, 200) - band_db(w, 6400, 12800)) < 2


def test_noise_is_deterministic_per_rng():
    a = noise(1000, np.random.default_rng(3), "pink")
    b = noise(1000, np.random.default_rng(3), "pink")
    assert np.array_equal(a, b)


def test_svf_lowpass_attenuates():
    x = noise(SR, np.random.default_rng(0), "white")
    y = svf(x, 1000.0, 0.707, "lp")
    assert y.dtype == np.float32
    assert band_db(y, 8000, 12000) - band_db(x, 8000, 12000) < -30


def test_svf_highpass_and_bandpass():
    x = noise(SR, np.random.default_rng(0), "white")
    hp = svf(x, 5000.0, 0.707, "hp")
    assert band_db(hp, 100, 500) - band_db(x, 100, 500) < -30
    bp = svf(x, 2000.0, 4.0, "bp")
    assert band_db(bp, 1800, 2200) - band_db(bp, 8000, 12000) > 20


def test_svf_bandpass_unity_centre_gain():
    x = osc("sine", 2000.0, SR)
    y = svf(x, 2000.0, 4.0, "bp")
    assert np.abs(y[SR // 2:]).max() == pytest.approx(1.0, abs=0.05)


def test_svf_cutoff_modulated_and_clamped():
    x = noise(SR, np.random.default_rng(0), "white")
    sweep = np.linspace(100.0, 20000.0, x.size)
    y = svf(x, sweep, 0.707, "lp")
    assert np.isfinite(y).all()
    y2 = svf(x, 1e6, 0.707, "lp")
    assert np.isfinite(y2).all() and np.abs(y2).max() < 20
    y3 = svf(x, 0.0, 0.707, "lp")
    assert np.isfinite(y3).all()


def test_adsr_shape():
    e = adsr(SR, 0.01, 0.1, 0.5, 0.2, gate_n=SR // 2)
    assert e.dtype == np.float32 and e.shape == (SR,)
    assert e.max() == pytest.approx(1, abs=1e-3)
    assert e[SR // 4] == pytest.approx(0.5, abs=1e-2)
    assert e[-1] < 1e-3


def test_adsr_zero_after_release_and_no_jumps():
    gate = SR // 2
    e = adsr(SR, 0.01, 0.1, 0.5, 0.1, gate_n=gate)
    assert np.all(e[gate + int(0.1 * SR) + 2:] == 0)
    assert np.abs(np.diff(e)).max() < 0.01


def test_adsr_zero_attack_and_short_gate():
    e = adsr(1000, 0.0, 0.0, 0.7, 0.0, gate_n=500)
    assert np.isfinite(e).all()
    assert e[0] == pytest.approx(0.7, abs=1e-6) or e[0] == pytest.approx(1.0, abs=1e-6)
    assert e[499] == pytest.approx(0.7, abs=1e-6)
    assert e[500:].max() == 0.0
    # gate ends mid-attack: release starts from the level reached, no jump
    e = adsr(SR, 0.1, 0.1, 0.5, 0.05, gate_n=int(0.05 * SR))
    peak = e[int(0.05 * SR) - 1]
    assert 0.3 < peak < 0.7
    assert e[int(0.05 * SR)] <= peak + 1e-6
    assert np.abs(np.diff(e)).max() < 0.01


def test_lowshelf_gain():
    sos = biquad("lowshelf", 100, 6.0, 0.707)
    assert sos.shape == (1, 6)
    assert gain_db_at(sos, 30) == pytest.approx(6, abs=0.5)
    assert abs(gain_db_at(sos, 5000)) < 0.3


@pytest.mark.parametrize("f0,q", [(0.0, 1.0), (SR / 2, 1.0), (1000.0, 0.0), (1000.0, -1.0)])
def test_biquad_rejects_bad_params(f0, q):
    with pytest.raises(ValueError):
        biquad("peak", f0, 3.0, q)


def test_biquad_kinds():
    peak = biquad("peak", 1000, 9.0, 1.0)
    assert gain_db_at(peak, 1000) == pytest.approx(9, abs=0.1)
    assert abs(gain_db_at(peak, 50)) < 0.5
    hi = biquad("highshelf", 5000, -6.0, 0.707)
    assert gain_db_at(hi, 18000) == pytest.approx(-6, abs=0.5)
    lp = biquad("lp", 1000, 12.0, 0.707)  # gain ignored
    assert gain_db_at(lp, 1000) == pytest.approx(-3, abs=0.2)
    assert gain_db_at(lp, 8000) < -30
    hp = biquad("hp", 1000, 12.0, 0.707)
    assert gain_db_at(hp, 1000) == pytest.approx(-3, abs=0.2)
    assert gain_db_at(hp, 100) < -30
    y = sosfilt(lp, np.ones(100))
    assert np.isfinite(y).all()
