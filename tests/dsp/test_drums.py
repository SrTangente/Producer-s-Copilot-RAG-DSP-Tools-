import numpy as np
import pytest

from app.composer.score import Note
from app.composer.theory import midi_to_hz
from app.dsp import SR
from app.dsp.drums import DrumKit, bass808, clap, hat, kick, snare
from app.dsp.presets import PRESET_META, PRESET_NAMES, PRESETS, PresetMeta
from app.render.quality import QUALITY
from tests.dsp.helpers import band_db, centroid, peak_hz, rms

RNG = np.random.default_rng


def test_kick_pitch_drops_and_decays():
    k = kick(1.0, RNG(0), pitch_start=150, pitch_end=50, sweep_ms=40, decay_ms=300, click=0.2)
    assert peak_hz(k[:400]) > peak_hz(k[4000:12000]) and peak_hz(k[4000:12000]) == pytest.approx(50, abs=8)
    assert rms(k[-2000:]) < 0.01 * rms(k[:2000])


def test_hat_is_bright():
    y = hat(1.0, RNG(0), open_=False, decay_ms=40, metallic=True)
    assert 8000 < centroid(y) < 11500  # bright but not fizzy
    assert band_db(y, 16000, 20000) < band_db(y, 7000, 11000) - 8


def test_open_hat_rings_longer_than_closed():
    closed = hat(1.0, RNG(0), open_=False, decay_ms=40, metallic=True)
    opened = hat(1.0, RNG(0), open_=True, decay_ms=300, metallic=True)
    assert opened.size > 3 * closed.size
    assert rms(opened[1500:2400]) > 5 * rms(closed[1500:2400])


def test_snare_has_tone_and_noise():
    s = snare(1.0, RNG(0), tone_hz=190, tone_decay_ms=90, noise_decay_ms=130, noise_hp=1500)
    assert peak_hz(s[:2000]) == pytest.approx(190, abs=40)
    assert centroid(s[:2000]) > 1000


def test_clap_has_several_bursts():
    c = clap(1.0, RNG(0), spread_ms=9, decay_ms=180)
    env = np.abs(c[: int(0.05 * SR)])
    block = int(0.002 * SR)
    levels = env[: env.size // block * block].reshape(-1, block).max(axis=1)
    peaks = [
        i for i in range(1, levels.size - 1)
        if levels[i] > levels[i - 1] and levels[i] >= levels[i + 1] and levels[i] > 0.3 * levels.max()
    ]
    assert len(peaks) >= 3


def test_drums_are_deterministic_and_scale_with_velocity():
    a = kick(0.5, RNG(3), pitch_start=150, pitch_end=50, sweep_ms=40, decay_ms=300, click=0.2)
    b = kick(0.5, RNG(3), pitch_start=150, pitch_end=50, sweep_ms=40, decay_ms=300, click=0.2)
    assert np.array_equal(a, b) and a.dtype == np.float32
    full = kick(1.0, RNG(3), pitch_start=150, pitch_end=50, sweep_ms=40, decay_ms=300, click=0.2)
    assert np.allclose(full * 0.5, a, atol=1e-6)


def test_bass808_follows_pitch_and_rings():
    y = bass808(1.0, RNG(0), freq=55.0, decay_ms=900, drive=2.0)
    assert peak_hz(y[4000:30000]) == pytest.approx(55, abs=4)
    assert y.size >= int(0.9 * SR)


def test_drumkit_places_hits_at_note_start():
    kit = DrumKit(kick, dict(pitch_start=150, pitch_end=50, sweep_ms=40, decay_ms=300, click=0.2))
    n = SR
    y = kit.render([Note(1.0, 0.25, 36, 1.0)], 120, n)  # beat 1 at 120 bpm = 0.5 s
    assert y.dtype == np.float32 and y.shape == (n,)
    start = round(0.5 * SR)
    assert np.abs(y[: start - 1]).max() == 0.0 and np.abs(y[start : start + 600]).max() > 0.2


def test_drumkit_velocity_cut_and_skip():
    kit = DrumKit(kick, dict(pitch_start=150, pitch_end=50, sweep_ms=40, decay_ms=300, click=0.2))
    n = 5000
    loud = kit.render([Note(0, 0.25, 36, 1.0)], 120, n)
    soft = kit.render([Note(0, 0.25, 36, 0.5)], 120, n)
    assert np.allclose(soft * 2, loud, atol=1e-6)
    assert kit.render([Note(100, 0.25, 36, 1.0)], 120, n).shape == (n,)  # past the end
    assert np.abs(kit.render([Note(100, 0.25, 36, 1.0)], 120, n)).max() == 0.0
    cut = kit.render([Note(0.45, 0.25, 36, 1.0)], 120, n)  # tail passes n
    assert cut.shape == (n,) and np.isfinite(cut).all()


def test_808_pitch_comes_from_the_note():
    kit = DrumKit(bass808, dict(decay_ms=900, drive=1.5), pitched=True)
    y = kit.render([Note(0, 1, 33, 1.0)], 120, SR)
    assert peak_hz(y[4000:30000]) == pytest.approx(midi_to_hz(33), abs=4)


def test_every_preset_renders_finite_audio():
    for name, make in PRESETS.items():
        y = make(QUALITY["lite"]).render([Note(0, 1, 48, 0.9)], 120, SR)
        assert y.dtype == np.float32 and y.shape == (SR,) and np.isfinite(y).all() and 0 < np.abs(y).max() <= 4, name


def test_preset_levels_are_consistent():
    for name, make in PRESETS.items():
        peak = float(np.abs(make(QUALITY["full"]).render([Note(0, 1, 48, 0.9)], 120, 2 * SR)).max())
        assert 0.2 <= peak <= 1.5, (name, peak)


def test_presets_are_deterministic():
    for name, make in PRESETS.items():
        notes = [Note(0, 0.5, 52, 0.8)]
        assert np.array_equal(make(QUALITY["lite"]).render(notes, 120, SR), make(QUALITY["lite"]).render(notes, 120, SR)), name


def test_preset_registry_is_consistent():
    assert set(PRESETS) == set(PRESET_NAMES) == set(PRESET_META)
    assert all(isinstance(m, PresetMeta) for m in PRESET_META.values())
    ducked = {n for n, m in PRESET_META.items() if m.duck}
    assert ducked == {"sub_bass", "reese_bass", "pluck_bass", "bass_808", "warm_pad", "glass_pad"}
    assert all(PRESET_META[n].saturation_db > 0 for n in ("reese_bass", "bass_808", "kick_lofi", "snare_lofi"))


def test_unison_follows_quality():
    pad_full = PRESETS["warm_pad"](QUALITY["full"])
    pad_lite = PRESETS["warm_pad"](QUALITY["lite"])
    assert pad_lite.unison <= QUALITY["lite"].unison_voices and pad_full.unison <= QUALITY["full"].unison_voices
    assert pad_lite.unison < pad_full.unison


def test_hats_are_bright_and_kicks_are_low():
    hats = PRESETS["hat_closed"](QUALITY["lite"]).render([Note(0, 0.25, 42, 0.9)], 120, 4000)
    assert 8000 < centroid(hats) < 11500
    k = PRESETS["kick_house"](QUALITY["lite"]).render([Note(0, 0.25, 36, 0.9)], 120, SR)
    assert 40 < peak_hz(k[3000:15000]) < 70


def test_textures_sound_for_the_note_duration_and_ignore_pitch():
    for name in ("vinyl_crackle", "tape_hiss", "riser"):
        inst = PRESETS[name](QUALITY["lite"])
        a = inst.render([Note(0, 2, 40, 0.9)], 120, 3 * SR)  # 2 beats at 120 = 1 s
        b = inst.render([Note(0, 2, 70, 0.9)], 120, 3 * SR)
        assert np.array_equal(a, b), name
        assert rms(a[: SR // 2]) > 0 and rms(a[SR + 4000 :]) == 0, name


def test_riser_brightens_over_time():
    y = PRESETS["riser"](QUALITY["lite"]).render([Note(0, 8, 60, 0.9)], 120, 5 * SR)
    assert centroid(y[3 * SR : 4 * SR]) > 2 * centroid(y[: SR // 2])


def _hits(name: str, count: int = 8):
    """Render ``count`` hits one beat apart (a 0.5 s slot each, longer than any hit's tail)."""
    inst = PRESETS[name](QUALITY["lite"])
    slot = SR // 2  # one beat at 120 bpm
    y = inst.render([Note(float(i), 0.1, 42, 0.9) for i in range(count)], 120, count * slot)
    return [y[i * slot : (i + 1) * slot] for i in range(count)]


def test_consecutive_noise_hits_are_not_identical():
    for name in ("hat_closed", "hat_open", "snare_tight", "clap", "kick_house"):
        hits = _hits(name)
        assert all(not np.array_equal(a, b) for a, b in zip(hits, hits[1:])), name
        assert len({h.tobytes() for h in hits}) == 4, name  # four variants, cycled


def test_rerendering_is_bit_identical():
    notes = [Note(i * 0.25, 0.1, 42, 0.8) for i in range(12)]
    for name in ("hat_closed", "snare_lofi", "clap", "kick_lofi"):
        a = PRESETS[name](QUALITY["lite"]).render(notes, 120, 2 * SR)
        b = PRESETS[name](QUALITY["lite"]).render(notes, 120, 2 * SR)
        assert np.array_equal(a, b), name


def test_snare_and_clap_noise_are_uncorrelated():
    s = _hits("snare_tight", 1)[0]
    c = _hits("clap", 1)[0]
    size = min(s.size, c.size, 4000)
    corr = np.corrcoef(s[:size], c[:size])[0, 1]
    assert abs(corr) < 0.2
    h = _hits("hat_closed", 1)[0]
    assert abs(np.corrcoef(s[:size], h[:size])[0, 1]) < 0.2


def test_808_note_duration_is_honoured():
    inst = PRESETS["bass_808"](QUALITY["lite"])
    n = 2 * SR
    short = inst.render([Note(0, 0.25, 33, 1.0)], 120, n)  # 0.125 s gate
    long = inst.render([Note(0, 4, 33, 1.0)], 120, n)
    gate = int(0.125 * SR)
    assert rms(short[gate + 3000 :]) == 0.0  # released and silent after ~30 ms
    assert rms(long[gate + 3000 : gate + 9000]) > 0.1  # the long note keeps ringing
    assert np.array_equal(short[:gate], long[:gate])


def test_808_is_cut_by_the_next_note():
    inst = PRESETS["bass_808"](QUALITY["lite"])
    two = inst.render([Note(0, 4, 33, 1.0), Note(1, 4, 40, 1.0)], 120, 2 * SR)  # second at 0.5 s
    first_only = inst.render([Note(0, 4, 33, 1.0)], 120, 2 * SR)
    cut = int(0.5 * SR)
    assert np.array_equal(two[: cut - 1], first_only[: cut - 1])
    second_only = inst.render([Note(1, 4, 40, 1.0)], 120, 2 * SR)
    tail = two[cut + 3000 :] - second_only[cut + 3000 :]
    assert rms(tail) < 1e-6
