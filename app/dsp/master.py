"""Master: true-peak limiter and a loudness-targeted master chain.

``limiter`` works in blocks of at most ``block_s`` seconds in float32, so the
4x oversampled detection never exists for the whole track at once (that is what
fits it in 512 MB). ``master`` shapes the mix with a gentle fixed bus chain and
then iterates gain and limiting until ``measure`` (BS.1770 through
``LoudnessMeter`` and ``TruePeakMeter``) reads the target loudness.
"""

import numpy as np
from numba import njit
from scipy.signal import resample_poly

from app.dsp import SR
from app.dsp.effects import compressor, eq
from app.tools import LoudnessMeter, SpectrumMeter, TruePeakMeter, _dbfs

_METER_BLOCK = 1 << 16  # frames fed to the meters at a time
_PAD = 32  # original-rate samples of context around a block for the resampler (filter reach: 10)
_SAFETY_DB = 0.1  # the sample-domain safety clip sits this far below the ceiling
_DETECT_MARGIN_DB = 0.2  # detector headroom: the 4x estimate plus the clip alone read up to ~0.03 dB over on the meter
_MAX_ITERATIONS = 4
_LOUDNESS_TOLERANCE = 0.3  # LU; the loop stops here (the product promises +-0.5)
_PROMISED_TOLERANCE = 0.5
_MAX_GAIN_DB = 60.0
_SILENCE_LUFS = -69.0

# Fixed bus chain: a 30 Hz high-pass for inaudible rumble that eats headroom, and a
# small high shelf for air (RBJ biquads, see ``biquad``).
_BUS_EQ = [("hp", 30.0, 0.0, 0.707), ("highshelf", 8000.0, 1.0, 0.7)]
# 2:1 at -18 dB with a slow attack (the transients pass), a 200 ms release and a
# soft knee, so the gain moves slowly enough not to pump.
_BUS_COMPRESSOR = {"threshold_db": -18.0, "ratio": 2.0, "attack_ms": 30.0, "release_ms": 200.0, "knee_db": 8.0}


@njit(cache=True)
def _gain_block(target, n, look, release_coef, hist, state):
    """Limiter gain for ``n`` samples from per-sample target gains.

    ``target`` has ``n + look`` entries (the last ``look`` are the future). The gain
    is the mean of the windowed minimum of the target over the next ``look + 1``
    samples, taken over the last ``look + 1`` positions, so it ramps down over
    ``look`` samples before a peak and is never above the target. A release
    recursion limits how fast it recovers. ``hist`` (the previous ``look`` window
    minima) and ``state`` (release gain, running first-block flag) carry across
    blocks. Window minima use a monotonic deque, O(n).
    """
    total = n + look
    mins = np.empty(look + n)
    deque = np.empty(total, np.int64)
    head = 0
    tail = 0
    for j in range(total):
        while tail > head and target[deque[tail - 1]] >= target[j]:
            tail -= 1
        deque[tail] = j
        tail += 1
        if j >= look:
            d = j - look
            while deque[head] < d:
                head += 1
            mins[look + d] = target[deque[head]]
    if state[1] > 0.5:  # first block: nothing before the start, repeat the first minimum
        for k in range(look):
            hist[k] = mins[look]
        state[1] = 0.0
    for k in range(look):
        mins[k] = hist[k]
    window = 0.0
    for k in range(look):
        window += mins[k]
    gain = np.empty(n)
    release = state[0]
    for d in range(n):
        window += mins[look + d]
        smooth = window / (look + 1)
        window -= mins[d]
        if smooth < release:
            release = smooth
        else:
            release = release_coef * release + (1.0 - release_coef) * smooth
        gain[d] = release
    for k in range(look):
        hist[k] = mins[n + k]
    state[0] = release
    return gain


def _block_peaks(x: np.ndarray, lo: int, hi: int, oversample: int) -> np.ndarray:
    """Peak magnitude per sample in ``[lo, hi)`` including the inter-sample peaks.

    Resamples ``_PAD`` samples of context either side (clipped at the signal's ends,
    where the whole-signal resampler would zero-pad too), so the result does not
    depend on where the block seams fall.
    """
    seg_lo, seg_hi = max(0, lo - _PAD), min(len(x), hi + _PAD)
    seg = x[seg_lo:seg_hi]
    if oversample == 1:
        return np.abs(seg[lo - seg_lo:hi - seg_lo]).max(axis=1)
    up = resample_poly(seg, oversample, 1, axis=0).astype(np.float32, copy=False)
    up = up[(lo - seg_lo) * oversample:(hi - seg_lo) * oversample]
    return np.abs(up).reshape(hi - lo, oversample, -1).max(axis=(1, 2))


def limiter(
    x_stereo: np.ndarray,
    ceiling_dbtp: float,
    lookahead_ms: float = 5.0,
    release_ms: float = 80.0,
    oversample: int = 4,
    block_s: float = 5.0,
) -> np.ndarray:
    """Look-ahead true-peak limiter for ``(n, channels)`` float32 audio.

    The peak is detected on a copy oversampled by ``oversample`` (``resample_poly``),
    the gain is computed at the original rate, ramps down over ``lookahead_ms``
    before each peak and releases exponentially over ``release_ms``. A final clip
    at ``ceiling - 0.1 dB`` on the samples catches what is left. There is no latency.

    The signal goes through in blocks of at most ``block_s`` seconds, carrying the
    gain state across seams, so the output equals a single-block run (to float
    rounding) while only one block is ever oversampled.
    """
    x = np.ascontiguousarray(x_stereo, dtype=np.float32)
    n_total = len(x)
    out = np.empty_like(x)
    look = max(int(round(lookahead_ms * 1e-3 * SR)), 1)
    release_coef = float(np.exp(-1.0 / max(release_ms * 1e-3 * SR, 1.0)))
    detect_ceiling = 10.0 ** ((ceiling_dbtp - _DETECT_MARGIN_DB) / 20.0)
    clip = np.float32(10.0 ** ((ceiling_dbtp - _SAFETY_DB) / 20.0))
    block = max(int(block_s * SR), 1)
    hist = np.ones(look)
    state = np.array([1.0, 1.0])  # release gain, "first block" flag
    for lo in range(0, n_total, block):
        hi = min(lo + block, n_total)
        n = hi - lo
        ahead = min(look, n_total - hi)
        peaks = _block_peaks(x, lo, hi + ahead, oversample)
        target = np.ones(n + look)
        target[:n + ahead] = np.minimum(1.0, detect_ceiling / np.maximum(peaks, 1e-12))
        gain = _gain_block(target, n, look, release_coef, hist, state)
        np.multiply(x[lo:hi], gain.astype(np.float32)[:, None], out=out[lo:hi])
        np.clip(out[lo:hi], -clip, clip, out=out[lo:hi])
    return out


def measure(x_stereo: np.ndarray, detailed: bool = True) -> dict:
    """Loudness report of a stereo signal, fed to the meters in blocks.

    Keys: ``lufs_i``, ``true_peak_dbfs``, ``lra``, ``short_term`` (LUFS, 3 s window
    every second, floored at -70) and ``bands`` (``SpectrumMeter`` band levels of the
    mono sum). With ``detailed=False`` only the first two are measured (``bands`` and
    ``lra`` are skipped and ``short_term`` is empty): enough for the master loop.
    """
    channels = x_stereo.shape[1]
    loudness = LoudnessMeter(SR, channels)
    peaks = TruePeakMeter(channels)
    spectrum = SpectrumMeter(SR) if detailed else None
    for lo in range(0, len(x_stereo), _METER_BLOCK):
        block = x_stereo[lo:lo + _METER_BLOCK].astype(np.float64)
        loudness.add(block)
        peaks.add(block)
        if spectrum is not None:
            spectrum.add(block.mean(axis=1))
    peaks.finish()
    report = {"lufs_i": loudness.integrated(), "true_peak_dbfs": _dbfs(peaks.true_peak),
              "lra": 0.0, "short_term": [], "bands": {}}
    if spectrum is not None:
        report["lra"] = loudness.loudness_range()
        report["short_term"] = loudness.short_term()
        report["bands"] = spectrum.result()["band_level_db"]
    return report


def master(x_stereo: np.ndarray, lufs_target: float, ceiling_dbtp: float, oversample: int) -> tuple[np.ndarray, dict]:
    """Bus EQ and compression, then gain and limiting until the target loudness.

    Returns ``(audio, report)`` with ``report`` holding ``before`` and ``after``
    (``measure`` of the input and the output), the total ``gain_db`` applied ahead
    of the limiter and the number of ``iterations``. Up to 4 iterations; each
    adds the remaining loudness error to the gain and stops once the error is
    within 0.3 LU and the true peak is at or under the ceiling. If it cannot get
    within 0.5 LU, the best attempt is returned with a ``warning`` in the report.
    """
    x = np.ascontiguousarray(x_stereo, dtype=np.float32)
    before = measure(x)
    if before["lufs_i"] <= _SILENCE_LUFS:
        return x.copy(), {"before": before, "after": before, "gain_db": 0.0, "iterations": 0,
                          "warning": "The mix is silent, so there is no loudness to target."}
    bus = compressor(eq(x, _BUS_EQ), **_BUS_COMPRESSOR)
    lufs = measure(bus, detailed=False)["lufs_i"]
    gain_db = 0.0
    best = (bus, 0.0, float("inf"), False)  # (audio, gain_db, error, within ceiling)
    iterations = 0
    for iterations in range(1, _MAX_ITERATIONS + 1):
        gain_db = float(np.clip(gain_db + lufs_target - lufs, -_MAX_GAIN_DB, _MAX_GAIN_DB))
        y = limiter(bus * np.float32(10.0 ** (gain_db / 20.0)), ceiling_dbtp, oversample=oversample)
        levels = measure(y, detailed=False)
        lufs = levels["lufs_i"]
        error = lufs - lufs_target
        within_ceiling = levels["true_peak_dbfs"] <= ceiling_dbtp
        if (within_ceiling, -abs(error)) > (best[3], -abs(best[2])):
            best = (y, gain_db, error, within_ceiling)
        if abs(error) <= _LOUDNESS_TOLERANCE and within_ceiling:
            break
    y, gain_db, error, within_ceiling = best
    report = {"before": before, "after": measure(y), "gain_db": gain_db, "iterations": iterations}
    if abs(error) > _PROMISED_TOLERANCE or not within_ceiling:
        report["warning"] = (
            f"Could not reach {lufs_target:g} LUFS within 0.5 LU under a {ceiling_dbtp:g} dBTP ceiling; "
            f"the master reads {report['after']['lufs_i']:.1f} LUFS.")
    return y, report
