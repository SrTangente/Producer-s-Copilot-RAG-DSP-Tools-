"""DSP primitives: oscillators, noise, envelopes and filters.

Everything returns mono float32 at ``SR``. Per-sample loops are numba-compiled
(``cache=True`` so the JIT cost is paid once per deployment).
"""

from typing import Literal

import numpy as np
from numba import njit

from app.dsp import SR

Shape = Literal["sine", "saw", "square", "triangle"]


# --------------------------------------------------------------------------
# Oscillators
# --------------------------------------------------------------------------


@njit(cache=True)
def _poly_blep(t, dt):
    """Classic two-sample PolyBLEP residual for a jump of 2 at phase 0.

    ``t`` is the phase in [0, 1) and ``dt`` the phase increment per sample.
    Only the samples adjacent to the discontinuity are touched, so the
    spectrum of the wave is not low-passed (unlike wider kernels).
    """
    if t < dt:
        t = t / dt
        return t + t - t * t - 1.0
    if t > 1.0 - dt:
        t = (t - 1.0) / dt
        return t * t + t + t + 1.0
    return 0.0


@njit(cache=True)
def _osc_loop(shape, freq, phase0, sr):
    """Phase-continuous oscillator; shape 0 sine, 1 saw, 2 square, 3 triangle."""
    n = freq.shape[0]
    out = np.empty(n, np.float32)
    phase = phase0 % 1.0
    # triangle starts on its steady-state trajectory (trough at phase 0), so
    # the leaky integrator has no start-up DC transient
    tri = -1.0 + 4.0 * phase if phase < 0.5 else 3.0 - 4.0 * phase
    leak = 1.0 - 2.0 * np.pi * 5.0 / sr  # ~5 Hz corner keeps the output DC-free
    for i in range(n):
        dt = freq[i] / sr
        if shape == 0:
            v = np.sin(2.0 * np.pi * phase)
        elif shape == 1:
            v = 2.0 * phase - 1.0 - _poly_blep(phase, dt)
        else:
            v = 1.0 if phase < 0.5 else -1.0
            v += _poly_blep(phase, dt)
            v -= _poly_blep((phase + 0.5) % 1.0, dt)
            if shape == 3:
                # leaky integrator of the band-limited square; gain 4*dt makes
                # the output swing +-1 and the leak keeps it DC-free
                tri = leak * tri + 4.0 * dt * v
                v = tri
        out[i] = v
        phase += dt
        if phase >= 1.0:
            phase -= 1.0
    return out


_SHAPES = {"sine": 0, "saw": 1, "square": 2, "triangle": 3}


def osc(shape: Shape, freq: np.ndarray | float, n: int, phase: float = 0.0) -> np.ndarray:
    """Oscillator. ``freq`` may be a per-sample array (phase-continuous).

    ``phase`` is in cycles (0..1). Saw and square use PolyBLEP; triangle is the
    leaky integral of the PolyBLEP square. ``freq`` is mirrored to |freq| and
    clamped to 0.45*SR (0.25*SR for triangle).
    """
    if shape not in _SHAPES:
        raise ValueError(f"unknown shape {shape!r}")
    f = np.broadcast_to(np.asarray(freq, np.float64), (n,)) if np.ndim(freq) == 0 else np.asarray(freq, np.float64)
    if f.shape != (n,):
        raise ValueError("freq array must have length n")
    # Guard: negative frequencies are mirrored; the BLEP windows would overlap
    # above fs/4 (0.45*SR for sine/saw/square is the practical limit) and the
    # leaky triangle integrator stays well-behaved up to fs/4.
    f = np.minimum(np.abs(f), (0.25 if shape == "triangle" else 0.45) * SR)
    f = np.ascontiguousarray(f)
    return _osc_loop(_SHAPES[shape], f, phase, float(SR))


# --------------------------------------------------------------------------
# Noise
# --------------------------------------------------------------------------


# The Kellet filter's output RMS for unit white input is ~2.974 (mean of 20 seeds
# x 10 s, spread 0.02); a fixed gain keeps the level identical across chunks.
_PINK_GAIN = 1.0 / 2.974


@njit(cache=True)
def _pink_filter(w):
    """Paul Kellet's economy pink filter (about -3 dB/octave)."""
    out = np.empty(w.shape[0], np.float32)
    b0 = b1 = b2 = 0.0
    for i in range(w.shape[0]):
        x = w[i]
        b0 = 0.99765 * b0 + x * 0.0990460
        b1 = 0.96300 * b1 + x * 0.2965164
        b2 = 0.57000 * b2 + x * 1.0526913
        out[i] = b0 + b1 + b2 + x * 0.1848
    return out


def noise(n: int, rng: np.random.Generator, color: Literal["white", "pink"] = "white") -> np.ndarray:
    """Unit-RMS noise. White is Gaussian; pink is Kellet-filtered with a fixed gain."""
    w = rng.standard_normal(n)
    if color == "white":
        return w.astype(np.float32)
    if color != "pink":
        raise ValueError(f"unknown colour {color!r}")
    return _pink_filter(w) * np.float32(_PINK_GAIN)


# --------------------------------------------------------------------------
# Envelope
# --------------------------------------------------------------------------


def adsr(n: int, a: float, d: float, s: float, r: float, gate_n: int) -> np.ndarray:
    """Linear ADSR of ``n`` samples; times in seconds.

    The gate is held for ``gate_n`` samples; the release ramps linearly from the
    level reached at that point to 0 over ``r`` seconds, then stays at 0.
    """
    t = np.arange(n, dtype=np.float64)
    an, dn, rn = a * SR, d * SR, r * SR
    gate_n = min(max(gate_n, 0), n)
    env = np.empty(n, np.float64)
    in_attack = t < an
    env[in_attack] = t[in_attack] / an if an > 0 else 1.0
    after = ~in_attack
    td = t[after] - an
    env[after] = s + (1.0 - s) * (1.0 - td / dn) if dn > 0 else s
    if dn > 0:
        env[after] = np.where(td < dn, env[after], s)
    level = env[gate_n - 1] if gate_n > 0 else 0.0
    rel = t[gate_n:] - gate_n
    env[gate_n:] = level * (1.0 - rel / rn) if rn > 0 else 0.0
    env[gate_n:] = np.clip(env[gate_n:], 0.0, None)
    return env.astype(np.float32)


# --------------------------------------------------------------------------
# Filters
# --------------------------------------------------------------------------


@njit(cache=True)
def _svf_loop(x, cutoff, k, mode, sr):
    """Simper/Cytomic TPT state-variable filter; mode 0 lp, 1 hp, 2 bp."""
    n = x.shape[0]
    out = np.empty(n, np.float32)
    ic1 = 0.0
    ic2 = 0.0
    nyq_lim = 0.49 * sr
    for i in range(n):
        fc = cutoff[i]
        if fc < 10.0:
            fc = 10.0
        elif fc > nyq_lim:
            fc = nyq_lim
        g = np.tan(np.pi * fc / sr)
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        v0 = x[i]
        v3 = v0 - ic2
        v1 = a1 * ic1 + a2 * v3
        v2 = ic2 + a2 * ic1 + a3 * v3
        ic1 = 2.0 * v1 - ic1
        ic2 = 2.0 * v2 - ic2
        if mode == 0:
            out[i] = v2
        elif mode == 1:
            out[i] = v0 - k * v1 - v2
        else:
            out[i] = k * v1
    return out


_SVF_MODES = {"lp": 0, "hp": 1, "bp": 2}


def svf(x: np.ndarray, cutoff: np.ndarray | float, q: float, mode: Literal["lp", "hp", "bp"]) -> np.ndarray:
    """State-variable filter (Simper/Cytomic TPT) with per-sample cutoff.

    ``q`` > 0 (0.707 is Butterworth-like for lp/hp). Cutoff is clamped to
    [10 Hz, 0.49 * SR]. The bandpass is k*v1: unity gain at the centre frequency for any q.
    """
    if mode not in _SVF_MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if q <= 0:
        raise ValueError("q must be > 0")
    # float32 input and cutoff are used as they are (no float64 copies of long buffers)
    x = np.ascontiguousarray(x, dtype=np.float32 if x.dtype == np.float32 else np.float64)
    fc = np.asarray(cutoff)
    fc = np.broadcast_to(fc if fc.dtype == np.float32 else fc.astype(np.float64), x.shape)
    return _svf_loop(x, np.ascontiguousarray(fc), 1.0 / q, _SVF_MODES[mode], float(SR))


def biquad(
    kind: Literal["peak", "lowshelf", "highshelf", "hp", "lp"],
    f0: float,
    gain_db: float,
    q: float,
) -> np.ndarray:
    """RBJ cookbook biquad as a (1, 6) SOS array for ``scipy.signal.sosfilt``.

    ``hp`` and ``lp`` ignore ``gain_db``.
    """
    if not 0.0 < f0 < SR / 2:
        raise ValueError("f0 must be in (0, SR/2)")
    if q <= 0:
        raise ValueError("q must be > 0")
    w0 = 2.0 * np.pi * f0 / SR
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    A = 10.0 ** (gain_db / 40.0)
    if kind == "peak":
        b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    elif kind in ("lowshelf", "highshelf"):
        tsa = 2.0 * np.sqrt(A) * alpha
        if kind == "lowshelf":
            b = [A * ((A + 1) - (A - 1) * cw + tsa), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - tsa)]
            a = [(A + 1) + (A - 1) * cw + tsa, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - tsa]
        else:
            b = [A * ((A + 1) + (A - 1) * cw + tsa), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - tsa)]
            a = [(A + 1) - (A - 1) * cw + tsa, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - tsa]
    elif kind == "lp":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "hp":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return np.array([[b[0] / a[0], b[1] / a[0], b[2] / a[0], 1.0, a[1] / a[0], a[2] / a[0]]])
