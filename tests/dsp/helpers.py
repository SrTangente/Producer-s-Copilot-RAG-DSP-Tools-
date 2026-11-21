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


def cents(f: float, ref: float) -> float:
    """Absolute pitch distance in cents between two frequencies."""
    return float(abs(1200.0 * np.log2(f / ref)))


def centroid(x: np.ndarray, sr: int = SR) -> float:
    """Spectral centroid (Hz) of the Hann-windowed magnitude spectrum."""
    mag = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    freqs = np.fft.rfftfreq(x.size, 1.0 / sr)
    return float((freqs * mag).sum() / (mag.sum() + 1e-20))


def has_peak_near(x: np.ndarray, hz: float, tol_hz: float = 10.0, min_db: float = 15.0, sr: int = SR) -> bool:
    """True if the spectrum has a peak within ``tol_hz`` of ``hz``.

    The peak must stand ``min_db`` above the median magnitude of the +-500 Hz
    neighbourhood (the band within ``tol_hz`` excluded), so a mere skirt of a
    stronger neighbour does not count.
    """
    mag = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    freqs = np.fft.rfftfreq(x.size, 1.0 / sr)
    near = np.abs(freqs - hz) <= tol_hz
    around = (np.abs(freqs - hz) <= 500.0) & ~near
    if not near.any() or not around.any():
        return False
    return bool(mag[near].max() >= np.median(mag[around]) * 10.0 ** (min_db / 20.0))


def rms(x: np.ndarray) -> float:
    """Root-mean-square level."""
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def rt60(x: np.ndarray, sr: int = SR) -> float:
    """Reverberation time (s) of an impulse response.

    Schroeder backward integration of the squared signal; the decay slope is a
    least-squares line fitted between -5 and -35 dB and extrapolated to -60 dB.
    """
    energy = np.cumsum(np.square(x, dtype=np.float64)[::-1])[::-1]
    edc = 10 * np.log10(energy / energy[0] + 1e-30)
    sel = (edc <= -5.0) & (edc >= -35.0)
    t = np.arange(x.size)[sel] / sr
    slope = np.polyfit(t, edc[sel], 1)[0]
    return float(-60.0 / slope)
