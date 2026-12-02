"""Effects: EQ, compressor, saturation, delay, FDN reverb and ducking.

Inputs are mono ``(n,)`` or stereo ``(n, 2)`` float32 at ``SR``; outputs keep
the input's shape and dtype (``delay`` and ``fdn_reverb`` take and return
stereo). Per-sample loops are numba-compiled and write straight into a
preallocated output, so memory stays at about one extra buffer per call.
"""

import numpy as np
from numba import njit
from scipy.signal import sosfilt

from app.dsp import SR
from app.dsp.core import biquad

# --------------------------------------------------------------------------
# EQ
# --------------------------------------------------------------------------


def eq(x: np.ndarray, bands: list[tuple[str, float, float, float]]) -> np.ndarray:
    """Chain of biquads. Each band is ``(kind, f0_hz, gain_db, q)`` (see ``biquad``).

    Filters along axis 0, so mono and stereo both work; the dtype is kept.
    """
    # Memory exception: sosfilt runs in float64 (a float64 pass plus the float32
    # copy, about 3x the input at peak). The accuracy matters for low-frequency
    # biquads, whose poles sit very close to the unit circle.
    if not bands:
        return x.copy()
    sos = np.vstack([biquad(kind, f0, gain_db, q) for kind, f0, gain_db, q in bands])
    return sosfilt(sos, x, axis=0).astype(x.dtype, copy=False)


# --------------------------------------------------------------------------
# Compressor
# --------------------------------------------------------------------------

_RMS_WINDOW_S = 0.010


@njit(cache=True)
def _compressor_loop(x, det, out, threshold_db, ratio, attack_coef, release_coef, knee_db, makeup_db, win):
    """Feed-forward compressor; the gain is smoothed in dB.

    ``det`` (n, k) is the detector input; its channels are RMS-averaged over
    ``win`` samples separately and the loudest one drives the gain (linked).
    """
    n, nch = x.shape
    k = det.shape[1]
    ring = np.zeros((win, k))
    sums = np.zeros(k)
    pos = 0
    gain_db = 0.0
    for i in range(n):
        ms = 0.0
        for c in range(k):
            v = det[i, c]
            sq = v * v
            sums[c] += sq - ring[pos, c]
            ring[pos, c] = sq
            if sums[c] < 0.0:
                sums[c] = 0.0
            if sums[c] > ms:
                ms = sums[c]
        pos += 1
        if pos == win:
            pos = 0
        level = 10.0 * np.log10(ms / win + 1e-12)
        over = level - threshold_db
        if 2.0 * over < -knee_db:
            target = 0.0
        elif 2.0 * abs(over) <= knee_db:
            t = over + 0.5 * knee_db
            target = (1.0 / ratio - 1.0) * t * t / (2.0 * knee_db)
        else:
            target = (1.0 / ratio - 1.0) * over
        coef = attack_coef if target < gain_db else release_coef
        gain_db = coef * gain_db + (1.0 - coef) * target
        g = 10.0 ** ((gain_db + makeup_db) / 20.0)
        for c in range(nch):
            out[i, c] = x[i, c] * g
    return out


def compressor(
    x: np.ndarray,
    threshold_db: float,
    ratio: float,
    attack_ms: float,
    release_ms: float,
    knee_db: float = 6.0,
    makeup_db: float = 0.0,
    sidechain: np.ndarray | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """RMS compressor with soft knee (mono or stereo-linked).

    The detector is a 10 ms RMS of the input (max over channels), or of the mono
    ``sidechain`` signal when given (same length). ``threshold_db`` and
    ``knee_db`` are in dB, ``ratio`` is x:1, times in ms. The gain is smoothed in
    dB with ``attack_ms`` (more reduction) and ``release_ms`` (less reduction)
    and ``makeup_db`` is added after. The 10 ms detector window means about
    5-10 ms of a transient passes before the gain follows at a 5 ms attack:
    this is deliberate, it keeps the punch.

    ``out`` (float32, contiguous, the shape of ``x``) receives the result; it may be
    ``x`` itself to compress in place (each sample is read before it is written).
    """
    if ratio < 1.0:
        raise ValueError("ratio must be >= 1")
    x2 = np.ascontiguousarray(x, dtype=np.float32)
    x2 = x2.reshape(x2.shape[0], -1)
    if sidechain is None:
        det = x2
    else:
        det = np.ascontiguousarray(sidechain, dtype=np.float32).reshape(-1, 1)
        if det.shape[0] != x2.shape[0]:
            raise ValueError("sidechain must have the same length as x")
    attack = float(np.exp(-1.0 / max(attack_ms * 1e-3 * SR, 1.0)))
    release = float(np.exp(-1.0 / max(release_ms * 1e-3 * SR, 1.0)))
    win = max(int(_RMS_WINDOW_S * SR), 1)
    dest = np.empty(x2.shape, np.float32) if out is None else out.reshape(x2.shape)
    _compressor_loop(x2, det, dest, threshold_db, ratio, attack, release, max(knee_db, 1e-6), makeup_db, win)
    return dest.reshape(x.shape)


# --------------------------------------------------------------------------
# Saturation
# --------------------------------------------------------------------------

_REF_AMP = 0.1  # the -20 dBFS sine the level compensation is calibrated on


def saturate(x: np.ndarray, drive_db: float, mix: float) -> np.ndarray:
    """``tanh`` waveshaper with level compensation.

    ``drive_db`` is the pre-gain in dB and ``mix`` the wet amount (0 dry, 1
    saturated). The output gain is set so a -20 dBFS (0.1 peak) sine keeps its
    RMS at any drive; louder material is still squashed, and since the
    compensation is calibrated at -20 dBFS, hot inputs come out quieter than they
    went in. There is no oversampling, so strong drive can alias.
    """
    drive = 10.0 ** (drive_db / 20.0)
    ref = np.sin(np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False))
    comp = _REF_AMP / np.sqrt(2.0) / np.sqrt(np.mean(np.tanh(drive * _REF_AMP * ref) ** 2))
    x = np.asarray(x, np.float32)
    wet = np.multiply(x, np.float32(drive))
    np.tanh(wet, out=wet)
    wet *= np.float32(comp * mix)
    if mix < 1.0:
        wet += np.float32(1.0 - mix) * x
    return wet


# --------------------------------------------------------------------------
# Delay
# --------------------------------------------------------------------------

_MAX_FEEDBACK = 0.95


@njit(cache=True)
def _delay_loop(x, d, feedback, a_lp, a_hp, ping_pong):
    """Stereo delay line pair; the feedback is high- and low-passed (one pole each)."""
    n = x.shape[0]
    out = np.zeros((n, 2), np.float32)
    buf = np.zeros((2, d))
    lp = np.zeros(2)
    hp = np.zeros(2)
    pos = 0
    fb = np.zeros(2)
    for i in range(n):
        for c in range(2):
            wet = buf[c, pos]
            out[i, c] = wet
            lp[c] += a_lp * (wet - lp[c])
            hp[c] += a_hp * (lp[c] - hp[c])
            fb[c] = feedback * (lp[c] - hp[c])
        if ping_pong:
            buf[0, pos] = 0.5 * (x[i, 0] + x[i, 1]) + fb[1]
            buf[1, pos] = fb[0]
        else:
            buf[0, pos] = x[i, 0] + fb[0]
            buf[1, pos] = x[i, 1] + fb[1]
        pos += 1
        if pos == d:
            pos = 0
    return out


def delay(
    x: np.ndarray,
    bpm: float,
    division: float,
    feedback: float,
    hp: float,
    lp: float,
    ping_pong: bool = True,
) -> np.ndarray:
    """Tempo-synced stereo delay; returns only the wet signal, same length as ``x``.

    ``division`` is the delay time in beats (0.25 = a sixteenth). ``hp`` and
    ``lp`` (Hz) are one-pole filters in the feedback path, which is clamped to
    ``feedback`` < 0.95. With ``ping_pong`` the input (summed to mono) enters the
    left line and every repeat alternates sides.
    """
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("delay expects a stereo (n, 2) array")
    if bpm <= 0 or division <= 0:
        raise ValueError("bpm and division must be > 0")
    d = max(int(60.0 / bpm * division * SR), 1)
    feedback = float(np.clip(feedback, 0.0, _MAX_FEEDBACK))
    a_lp = 1.0 - np.exp(-2.0 * np.pi * min(lp, 0.45 * SR) / SR)
    a_hp = 1.0 - np.exp(-2.0 * np.pi * max(hp, 1.0) / SR)
    return _delay_loop(np.ascontiguousarray(x, dtype=np.float32), d, feedback, a_lp, a_hp, ping_pong)


# --------------------------------------------------------------------------
# FDN reverb
# --------------------------------------------------------------------------


def _primes(lo: int, hi: int) -> list[int]:
    """Primes in [lo, hi]."""
    return [p for p in range(lo, hi + 1) if p > 1 and all(p % q for q in range(2, int(p**0.5) + 1))]


_FDN_PRIMES = _primes(1000, 4500)


def _is_prime(v: int) -> bool:
    """Trial-division primality test (lengths are a few thousand at most)."""
    return v > 1 and all(v % q for q in range(2, int(v**0.5) + 1))


def _nearest_prime(v: int, taken: set[int]) -> int:
    """The prime closest to ``v`` that is not in ``taken``."""
    for off in range(0, v + 2):
        for cand in (v - off, v + off):
            if cand not in taken and _is_prime(cand):
                return cand
    raise ValueError("no prime found")


def _line_lengths(n_lines: int, size: float) -> np.ndarray:
    """``n_lines`` primes spread over 1000-4500 samples, scaled by ``size``.

    Each scaled length is moved to the nearest unused prime so the lines stay
    mutually coprime at any ``size``.
    """
    idx = np.linspace(0, len(_FDN_PRIMES) - 1, n_lines).round().astype(int)
    taken: set[int] = set()
    out = []
    for base in np.array(_FDN_PRIMES)[idx]:
        p = _nearest_prime(max(int(round(base * size)), 2), taken)
        taken.add(p)
        out.append(p)
    return np.array(out, np.int64)


# Input diffusion: four series Schroeder allpasses (coprime, ~5-20 ms at 44.1 kHz).
_DIFFUSER_LENGTHS = np.array([233, 389, 607, 853], np.int64)
_DIFFUSER_GAIN = 0.65


@njit(cache=True)
def _fdn_loop(x, lengths, gains, damp, tap_l, tap_r, pre, in_gain, out_gain, ap_len, ap_g):
    """Feedback delay network: ``lengths`` lines, normalised Hadamard mixing.

    The mono input goes through the predelay and then the series allpass
    diffuser (``ap_len`` samples, gain ``ap_g``) before entering the lines.
    """
    n = x.shape[0]
    lines = lengths.shape[0]
    out = np.zeros((n, 2), np.float32)
    buf = np.zeros((lines, lengths.max()))
    pos = np.zeros(lines, np.int64)
    lp = np.zeros(lines)
    d = np.zeros(lines)
    pre_buf = np.zeros(max(pre, 1))
    ap_buf = np.zeros((ap_len.shape[0], ap_len.max()))
    ap_pos = np.zeros(ap_len.shape[0], np.int64)
    ppos = 0
    norm = 1.0 / np.sqrt(lines)
    for i in range(n):
        m = 0.5 * (x[i, 0] + x[i, 1])
        if pre > 0:
            old = pre_buf[ppos]
            pre_buf[ppos] = m
            m = old
            ppos += 1
            if ppos == pre:
                ppos = 0
        for a in range(ap_len.shape[0]):
            delayed = ap_buf[a, ap_pos[a]]
            w = m + ap_g * delayed
            ap_buf[a, ap_pos[a]] = w
            m = delayed - ap_g * w
            ap_pos[a] += 1
            if ap_pos[a] == ap_len[a]:
                ap_pos[a] = 0
        ol = 0.0
        orr = 0.0
        for k in range(lines):
            v = buf[k, pos[k]]
            ol += tap_l[k] * v
            orr += tap_r[k] * v
            lp[k] = (1.0 - damp) * v + damp * lp[k]
            d[k] = gains[k] * lp[k]
        out[i, 0] = ol * out_gain
        out[i, 1] = orr * out_gain
        h = 1  # in-place fast Walsh-Hadamard transform
        while h < lines:
            for s in range(0, lines, 2 * h):
                for j in range(s, s + h):
                    a = d[j]
                    b = d[j + h]
                    d[j] = a + b
                    d[j + h] = a - b
            h *= 2
        for k in range(lines):
            w = d[k] * norm + m * in_gain
            if abs(w) < 1e-25:
                w = 0.0  # flush denormals in long silent tails
            buf[k, pos[k]] = w
            pos[k] += 1
            if pos[k] == lengths[k]:
                pos[k] = 0
    return out


def fdn_reverb(
    x: np.ndarray,
    decay_s: float,
    predelay_ms: float,
    damping: float,
    size: float,
    n_lines: int,
) -> np.ndarray:
    """Feedback delay network reverb; returns only the wet signal.

    ``x`` is stereo ``(n, 2)`` (summed to mono into the network); the output has
    the same length, so the tail is cut at the end of the input. ``decay_s`` is
    the RT60 in seconds, ``predelay_ms`` in ms, ``damping`` in [0, 1) is a
    one-pole lowpass per line (0 = bright) and ``size`` scales the prime line
    lengths (1000-4500 samples, each moved to the nearest prime). ``n_lines``
    must be 4 or 8 (power of two). The input first passes four series allpass
    diffusers (5-20 ms) so even 4 lines give a dense, decorrelated onset.
    RT60 runs slightly long when ``damping`` is above 0.9.
    """
    if n_lines not in (4, 8):
        raise ValueError("n_lines must be 4 or 8")
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError("fdn_reverb expects a stereo (n, 2) array")
    if decay_s <= 0 or size <= 0:
        raise ValueError("decay_s and size must be > 0")
    damping = float(np.clip(damping, 0.0, 0.99))
    lengths = _line_lengths(n_lines, size)
    gains = 10.0 ** (-3.0 * lengths / (decay_s * SR))
    idx = np.arange(n_lines)
    # two orthogonal Hadamard rows (+-1 patterns) give decorrelated left/right taps
    tap_l = np.array([(-1.0) ** bin(i & 1).count("1") for i in idx])
    tap_r = np.array([(-1.0) ** bin(i & 2).count("1") for i in idx])
    pre = int(predelay_ms * 1e-3 * SR)
    return _fdn_loop(
        np.ascontiguousarray(x, dtype=np.float32), lengths, gains, damping, tap_l, tap_r, pre,
        1.0 / np.sqrt(n_lines), 1.0 / np.sqrt(n_lines), _DIFFUSER_LENGTHS, _DIFFUSER_GAIN,
    )


# --------------------------------------------------------------------------
# Ducking
# --------------------------------------------------------------------------


@njit(cache=True)
def _duck_loop(kick, floor, release_coef, peak):
    """Peak follower with instant attack and exponential release, mapped to a gain."""
    n = kick.shape[0]
    out = np.empty(n, np.float32)
    env = 0.0
    for i in range(n):
        a = abs(kick[i])
        env = a if a > env else env * release_coef
        e = env / peak
        out[i] = 1.0 - (1.0 - floor) * e
    return out


def duck_envelope(kick: np.ndarray, depth_db: float, release_ms: float) -> np.ndarray:
    """Sidechain gain curve for a mono ``kick`` signal (float32, same length).

    Envelope follower on |kick| (instant attack, exponential release of
    ``release_ms``), normalised by its maximum over the input so every kick peak
    ducks by the full ``depth_db`` whatever the kick level: the gain runs from 1
    down to ``10**(-depth_db/20)`` at the loudest peak. A silent kick gives 1.
    """
    kick = np.ascontiguousarray(kick, dtype=np.float32)
    peak = float(max(kick.max(initial=0.0), -kick.min(initial=0.0)))
    if peak <= 0.0:
        return np.ones(kick.shape[0], np.float32)
    release = float(np.exp(-1.0 / max(release_ms * 1e-3 * SR, 1.0)))
    return _duck_loop(kick, 10.0 ** (-depth_db / 20.0), release, peak)
