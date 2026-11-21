import numpy as np
import pytest

from app.composer.score import Note
from app.composer.theory import midi_to_hz
from app.dsp import SR
from app.dsp.synths import FM, KarplusStrong, Subtractive
from tests.dsp.helpers import centroid, cents, has_peak_near, peak_hz

AMP = (0.01, 0.1, 0.7, 0.2)
FILT = (0.01, 0.2, 0.3, 0.2)


def _saw(**kw):
    args = dict(osc_shapes=["saw"], unison=1, detune_cents=0, cutoff=4000, env_amount=0.0, q=0.7,
                amp_env=(0.001, 0.0, 1.0, 0.05), filt_env=(0, 0, 0, 0))
    args.update(kw)
    return Subtractive(**args)


def test_subtractive_pitch_and_length():
    y = Subtractive(["saw"], 3, 12, 2000, 0.5, 0.7, AMP, FILT).render([Note(0, 1, 57, 0.8)], bpm=120, n=SR)
    assert y.dtype == np.float32 and y.shape == (SR,)
    assert peak_hz(y[: SR // 2]) == pytest.approx(220, abs=2)


def test_karplus_strong_in_tune():
    for midi in (40, 52, 64, 76):
        y = KarplusStrong(0.6, 0.996, 0.2).render([Note(0, 4, midi, 1.0)], bpm=60, n=2 * SR)
        assert cents(peak_hz(y[2000:20000]), midi_to_hz(midi)) < 5


def test_fm_bell_has_inharmonic_partials():
    y = FM([1.0, 3.5], [0, 2.0], (0.001, 1.0, 0.0, 0.5), (0.001, 0.8, 0.1, 0.5)).render([Note(0, 2, 69, 1)], 60, SR)
    assert has_peak_near(y, 440 * 3.5, tol_hz=10)


def test_cutoff_automation_darkens():
    synth = Subtractive(["saw"], 1, 0, 8000, 0, 0.7, (0.001, 0, 1, 0.01), (0, 0, 0, 0))
    open_ = synth.render([Note(0, 4, 45, 1)], 60, 4 * SR, {"cutoff": np.ones(4 * SR)})
    closed = synth.render([Note(0, 4, 45, 1)], 60, 4 * SR, {"cutoff": np.full(4 * SR, 0.1)})
    assert centroid(closed) < 0.5 * centroid(open_)


def test_silence_without_notes():
    assert not FM([1], [0], (0, 0, 1, 0), (0, 0, 0, 0)).render([], 120, 1000).any()


@pytest.mark.parametrize("make", [
    lambda: _saw(),
    lambda: FM([1.0, 2.0], [0, 1.0], (0.001, 0.1, 0.8, 0.1), (0.001, 0.1, 0.8, 0.1)),
    lambda: KarplusStrong(0.6, 0.99, 0.2),
])
def test_timing_tail_and_skipped_notes(make):
    synth = make()
    n = SR
    y = synth.render([Note(1, 0.5, 60, 1.0), Note(100, 1, 60, 1.0)], bpm=60, n=n)  # beat 1 = 1 s = sample SR
    assert y.shape == (n,) and not y.any()  # starts at/after n: skipped
    y = synth.render([Note(0.5, 0.25, 60, 1.0)], bpm=120, n=SR * 2)
    start = round(0.5 * 60 / 120 * SR)
    assert not y[:start].any() and np.abs(y[start : start + 2000]).max() > 0.05
    assert np.abs(y[start + SR :]).max() < 0.05  # the tail has ended well within a second


def test_tail_cut_at_n_and_float32():
    y = _saw().render([Note(0, 1, 60, 1.0)], bpm=120, n=int(0.52 * SR))  # gate 0.5 s, tail would pass n
    assert y.shape == (int(0.52 * SR),) and y.dtype == np.float32 and np.abs(y[-100:]).max() > 0


def test_velocity_is_linear_and_polyphony_sums():
    s = _saw()
    a = s.render([Note(0, 1, 60, 1.0)], 120, SR)
    b = s.render([Note(0, 1, 60, 0.5)], 120, SR)
    np.testing.assert_allclose(b, 0.5 * a, atol=1e-5)
    c = s.render([Note(0, 1, 67, 1.0)], 120, SR)
    both = s.render([Note(0, 1, 60, 1.0), Note(0, 1, 67, 1.0)], 120, SR)
    np.testing.assert_allclose(both, a + c, atol=1e-4)


def test_single_note_peak_is_bounded_with_unison():
    y = Subtractive(["saw", "square"], 5, 15, 3000, 0.5, 0.7, AMP, FILT).render([Note(0, 1, 48, 1.0)], 120, SR)
    assert np.abs(y).max() < 1.2


def test_unison_is_deterministic():
    s = Subtractive(["saw"], 5, 20, 3000, 0, 0.7, AMP, FILT)
    np.testing.assert_array_equal(s.render([Note(0, 1, 52, 1)], 120, SR), s.render([Note(0, 1, 52, 1)], 120, SR))


def test_unison_widens_the_peak():
    one = _saw(cutoff=8000).render([Note(0, 2, 57, 1)], 60, 2 * SR)
    many = _saw(cutoff=8000, unison=5, detune_cents=25).render([Note(0, 2, 57, 1)], 60, 2 * SR)

    def spread(x):
        mag = np.abs(np.fft.rfft(x * np.hanning(x.size)))
        f = np.fft.rfftfreq(x.size, 1.0 / SR)
        sel = (f > 200) & (f < 240)
        return float(mag[sel].sum() / mag[sel].max())

    assert spread(many) > 1.5 * spread(one)


def test_gain_automation_scales_minus_40_db():
    s = _saw()
    full = s.render([Note(0, 1, 60, 1)], 120, SR, {"gain": np.ones(SR)})
    low = s.render([Note(0, 1, 60, 1)], 120, SR, {"gain": np.zeros(SR)})
    np.testing.assert_allclose(low, full * 0.01, atol=1e-5)
    np.testing.assert_allclose(s.render([Note(0, 1, 60, 1)], 120, SR), full, atol=1e-6)


def test_glide_legato_slides_instead_of_retriggering():
    notes = [Note(0, 1.0, 57, 1), Note(0.9, 1.0, 69, 1)]  # overlap -> legato
    glide = _saw(glide=0.2).render(notes, 60, 2 * SR)
    t = int(0.9 * SR)
    assert peak_hz(glide[int(0.3 * SR): int(0.8 * SR)]) == pytest.approx(220, abs=3)
    # shortly after the second note starts the single voice is mid-slide
    assert 260 < peak_hz(glide[t + int(0.04 * SR): t + int(0.09 * SR)]) < 430
    assert peak_hz(glide[t + int(0.4 * SR): t + int(0.9 * SR)]) == pytest.approx(440, abs=4)
    # without glide the old note keeps sounding at 220 under the new one
    plain = _saw().render(notes, 60, 2 * SR)
    assert peak_hz(plain[t + int(0.04 * SR): t + int(0.09 * SR)]) in (pytest.approx(220, abs=8), pytest.approx(440, abs=8))


def test_fm_cutoff_automation_dims_modulation():
    fm = FM([1.0, 2.0], [0, 4.0], (0.001, 0.1, 1.0, 0.1), (0.001, 0.1, 1.0, 0.1))
    bright = fm.render([Note(0, 2, 57, 1)], 60, 2 * SR, {"cutoff": np.ones(2 * SR)})
    dull = fm.render([Note(0, 2, 57, 1)], 60, 2 * SR, {"cutoff": np.full(2 * SR, 0.1)})
    assert centroid(dull) < centroid(bright)


def test_fm_pair_algorithm_has_two_carriers():
    y = FM([1.0, 1.0, 1.0, 2.0], [0, 0, 0, 0], (0.001, 0.0, 1.0, 0.1), (0, 0, 0, 0), algorithm="pair").render(
        [Note(0, 1, 69, 1)], 60, SR)
    assert has_peak_near(y, 440, 5) and has_peak_near(y, 880, 5) and not has_peak_near(y, 1320, 5)


def test_fm_rejects_bad_config():
    with pytest.raises(ValueError):
        FM([1.0, 2.0], [0.0], (0, 0, 1, 0), (0, 0, 1, 0))
    with pytest.raises(ValueError):
        FM([1.0], [0.0], (0, 0, 1, 0), (0, 0, 1, 0), algorithm="ring")


def test_karplus_decays_and_brightness_darkens():
    bright = KarplusStrong(1.0, 0.998, 0.2).render([Note(0, 2, 52, 1)], 60, 2 * SR)
    dark = KarplusStrong(0.1, 0.998, 0.2).render([Note(0, 2, 52, 1)], 60, 2 * SR)
    assert centroid(dark[:8000]) < centroid(bright[:8000])
    assert np.abs(bright[-4000:]).max() < np.abs(bright[:4000]).max()
