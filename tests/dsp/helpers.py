"""Measurement helpers shared by the DSP tests."""

import numpy as np
from scipy.signal import sosfreqz

from app.dsp import SR


def peak_hz(x: np.ndarray, sr: int = SR) -> float:
    """Frequency of the spectral maximum (Hann window, parabolic interpolation)."""
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    k = int(np.argmax(spec))
    if 0 < k < spec.size - 1:
        a, b, c = np.log(spec[k - 1] + 1e-20), np.log(spec[k] + 1e-20), np.log(spec[k + 1] + 1e-20)
        k = k + 0.5 * (a - c) / (a - 2 * b + c)
    return float(k * sr / x.size)


def band_db(x: np.ndarray, lo: float, hi: float, sr: int = SR) -> float:
    """Mean power (dB) of the Hann-windowed spectrum between lo and hi Hz."""
    power = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    freqs = np.fft.rfftfreq(x.size, 1.0 / sr)
    sel = (freqs >= lo) & (freqs <= hi)
    return float(10 * np.log10(power[sel].mean() + 1e-20))


def gain_db_at(sos: np.ndarray, hz: float, sr: int = SR) -> float:
    """Magnitude response (dB) of an SOS filter at one frequency."""
    _, h = sosfreqz(sos, worN=[hz], fs=sr)
    return float(20 * np.log10(np.abs(h[0]) + 1e-20))
