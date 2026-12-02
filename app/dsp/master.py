"""Master: true-peak limiter and a loudness-targeted master chain.

``limiter`` works in blocks of at most ``block_s`` seconds in float32, so the
4x oversampled detection never exists for the whole track at once (that is what
fits it in 512 MB). ``master`` shapes the mix with a gentle fixed bus chain and
then iterates gain and limiting until ``measure`` (BS.1770 through
``LoudnessMeter`` and ``TruePeakMeter``) reads the target loudness.
"""

import numpy as np
from numba import njit
from scipy.signal import resample_poly, sosfilt

from app.dsp import SR
from app.dsp.core import biquad
from app.dsp.effects import compressor
from app.tools import LoudnessMeter, SpectrumMeter, TruePeakMeter, _dbfs

_METER_BLOCK = 1 << 16  # frames fed to the meters at a time
_PAD = 32  # original-rate samples of context around a block for the resampler (filter reach: 10)
_BLOCK_S = 2.0  # default limiter block (at most 5 s: the brief's memory bound)
_PEAK_CHUNK = 1 << 14  # samples oversampled at a time inside a block
_SAFETY_DB = 0.1  # the sample-domain safety clip sits this far below the ceiling
_DETECT_MARGIN_DB = 0.2  # detector headroom: the 4x estimate plus the clip alone read up to ~0.03 dB over on the meter
_MAX_ITERATIONS = 4
_RETRY_MARGIN_DB = 0.1  # extra ceiling cut on the corrective pass, beyond the measured overshoot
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


def _block_peaks(seg: np.ndarray, lead: int, count: int, oversample: int) -> np.ndarray:
    """Peak magnitude per sample of ``seg[lead:lead + count]`` including inter-sample peaks.

    ``seg`` carries ``_PAD`` samples of context either side (fewer at the signal's
    ends, where the whole-signal resampler zero-pads too). The oversampling runs
    on chunks of ``_PEAK_CHUNK`` samples with that much context, so the result
    depends on neither the block seams nor the chunk seams, and the oversampled
    copy (float64 inside ``resample_poly``) stays about a second long.
    """
    if oversample == 1:
        return np.abs(seg[lead:lead + count]).max(axis=1)
    peaks = np.empty(count)
    for start in range(0, count, _PEAK_CHUNK):
        lo, hi = lead + start, lead + min(start + _PEAK_CHUNK, count)
        first = max(0, lo - _PAD)
        up = resample_poly(seg[first:min(len(seg), hi + _PAD)], oversample, 1, axis=0)
        up = up[(lo - first) * oversample:(hi - first) * oversample]
        peaks[start:start + hi - lo] = np.abs(up).reshape(hi - lo, oversample, -1).max(axis=(1, 2))
    return peaks


def _limit_blocks(x, ceiling_dbtp, lookahead_ms, release_ms, oversample, block_s, pre_gain_db):
    """Yield ``(lo, hi, limited)`` blocks of the limiter output.

    The caller may write each block back over ``x[lo:hi]`` before asking for the
    next: the generator keeps a copy of the ``_PAD`` samples of context it still
    needs from behind the block, and only reads ahead of it in ``x``.
    """
    n_total = len(x)
    look = max(int(round(lookahead_ms * 1e-3 * SR)), 1)
    release_coef = float(np.exp(-1.0 / max(release_ms * 1e-3 * SR, 1.0)))
    detect_ceiling = 10.0 ** ((ceiling_dbtp - _DETECT_MARGIN_DB) / 20.0)
    clip = np.float32(10.0 ** ((ceiling_dbtp - _SAFETY_DB) / 20.0))
    pre = np.float32(10.0 ** (pre_gain_db / 20.0))
    block = max(int(block_s * SR), 1)
    hist = np.ones(look)
    state = np.array([1.0, 1.0])  # release gain, "first block" flag
    prev = x[:0]  # original samples just behind the block
    for lo in range(0, n_total, block):
        hi = min(lo + block, n_total)
        n = hi - lo
        ahead = min(look, n_total - hi)
        seg = np.concatenate([prev, x[lo:min(n_total, hi + ahead + _PAD)]])
        seg *= pre
        peaks = _block_peaks(seg, len(prev), n + ahead, oversample)
        target = np.ones(n + look)
        target[:n + ahead] = np.minimum(1.0, detect_ceiling / np.maximum(peaks, 1e-12))
        gain = _gain_block(target, n, look, release_coef, hist, state)
        limited = seg[len(prev):len(prev) + n]
        limited *= gain.astype(np.float32)[:, None]
        np.clip(limited, -clip, clip, out=limited)
        prev = x[max(lo, hi - _PAD):hi].copy()
        yield lo, hi, limited


def limiter(
    x_stereo: np.ndarray,
    ceiling_dbtp: float,
    lookahead_ms: float = 5.0,
    release_ms: float = 80.0,
    oversample: int = 4,
    block_s: float = _BLOCK_S,
    pre_gain_db: float = 0.0,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Look-ahead true-peak limiter for ``(n, channels)`` float32 audio.

    The peak is detected on a copy oversampled by ``oversample`` (``resample_poly``),
    the gain is computed at the original rate, ramps down over ``lookahead_ms``
    before each peak and releases exponentially over ``release_ms``. A final clip
    at ``ceiling - 0.1 dB`` on the samples catches what is left. There is no latency.
    ``pre_gain_db`` is applied to each block before detection, so a louder copy of
    the input never exists in full.

    The signal goes through in blocks of ``block_s`` seconds (at most 5), carrying the
    gain state across seams, so the output equals a single-block run (to float
    rounding) while only one block is ever oversampled. ``out`` (float32, same
    shape) receives the result; pass ``x_stereo`` itself to limit in place.
    """
    x = np.ascontiguousarray(x_stereo, dtype=np.float32)
    dest = np.empty_like(x) if out is None else out
    for lo, hi, limited in _limit_blocks(x, ceiling_dbtp, lookahead_ms, release_ms, oversample, block_s, pre_gain_db):
        dest[lo:hi] = limited
    return dest


def _measure_blocks(blocks, detailed: bool) -> dict:
    """``measure`` over an iterable of ``(n, channels)`` blocks of any length."""
    loudness = peaks = spectrum = None
    for big in blocks:
        for lo in range(0, len(big), _METER_BLOCK):
            block = big[lo:lo + _METER_BLOCK].astype(np.float64)
            if loudness is None:
                loudness, peaks = LoudnessMeter(SR, block.shape[1]), TruePeakMeter(block.shape[1])
                spectrum = SpectrumMeter(SR) if detailed else None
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


def measure(x_stereo: np.ndarray, detailed: bool = True) -> dict:
    """Loudness report of a stereo signal, fed to the meters in blocks.

    Keys: ``lufs_i``, ``true_peak_dbfs``, ``lra``, ``short_term`` (LUFS, 3 s window
    every second, floored at -70) and ``bands`` (``SpectrumMeter`` band levels of the
    mono sum). With ``detailed=False`` only the first two are measured (``bands`` and
    ``lra`` are skipped and ``short_term`` is empty): enough for the master loop.
    """
    return _measure_blocks([x_stereo], detailed)


def _bus_chain(x: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Bus EQ then compression into one new float32 buffer.

    The EQ filters block by block in float64 (biquad state carried across blocks,
    which matters for the low-frequency high-pass) and stores float32; the
    compressor then works in place. ``out`` reuses a buffer of the same shape.
    """
    sos = np.vstack([biquad(kind, f0, gain_db, q) for kind, f0, gain_db, q in _BUS_EQ])
    zi = np.zeros((len(sos), 2, x.shape[1]))
    bus = np.empty_like(x) if out is None else out
    for lo in range(0, len(x), _METER_BLOCK):
        filtered, zi = sosfilt(sos, x[lo:lo + _METER_BLOCK], axis=0, zi=zi)
        bus[lo:lo + _METER_BLOCK] = filtered
    return compressor(bus, out=bus, **_BUS_COMPRESSOR)


def master(x_stereo: np.ndarray, lufs_target: float, ceiling_dbtp: float, oversample: int) -> tuple[np.ndarray, dict]:
    """Bus EQ and compression, then gain and limiting until the target loudness.

    Returns ``(audio, report)`` with ``report`` holding ``before`` and ``after``
    (``measure`` of the input and the output), the total ``gain_db`` applied ahead
    of the limiter, the limiter ceiling actually used (``ceiling_db``, below the
    requested one after a corrective pass) and the number of search ``iterations``.

    The search (up to 4 iterations) adds the remaining loudness error to the gain
    and stops within 0.3 LU; it limits with sample-peak detection (``oversample=1``)
    because integrated loudness hardly depends on the detector and the oversampled
    pass is the expensive one. Then one in-place pass with the requested
    ``oversample`` makes the output, which is measured with the true-peak meter. If
    that misses 0.5 LU or the ceiling, the bus is rebuilt and limited once more with
    the gain corrected by the measured error and, if the true peak went over, the
    limiter's ceiling lowered by the overshoot plus 0.1 dB (a coarse ``oversample``,
    such as the lite profile's 2, under-reads some inter-sample peaks) and the gain
    raised by as much, which a limited signal loses at the lower ceiling. If it is still
    off, the report gets a ``warning`` and the audio is returned as it is.
    """
    x = np.ascontiguousarray(x_stereo, dtype=np.float32)
    before = measure(x)
    if before["lufs_i"] <= _SILENCE_LUFS:
        return x.copy(), {"before": before, "after": before, "gain_db": 0.0, "iterations": 0,
                          "ceiling_db": ceiling_dbtp,
                          "warning": "The mix is silent, so there is no loudness to target."}
    bus = _bus_chain(x)
    lufs = measure(bus, detailed=False)["lufs_i"]
    gain_db, best = 0.0, (0.0, float("inf"))  # best = (gain_db, abs error) of the search
    iterations = 0
    for iterations in range(1, _MAX_ITERATIONS + 1):
        gain_db = _clamp_gain(gain_db + lufs_target - lufs)
        # the attempt is measured as it streams out of the limiter, never stored
        limited = (blk for _, _, blk in _limit_blocks(bus, ceiling_dbtp, 5.0, 80.0, 1, _BLOCK_S, gain_db))
        lufs = _measure_blocks(limited, False)["lufs_i"]
        if abs(lufs - lufs_target) < best[1]:
            best = (gain_db, abs(lufs - lufs_target))
        if abs(lufs - lufs_target) <= _LOUDNESS_TOLERANCE:
            break
    gain_db, limit_ceiling = best[0], ceiling_dbtp
    for attempt in range(2):
        y = limiter(bus, limit_ceiling, oversample=oversample, pre_gain_db=gain_db, out=bus)  # in place
        after = measure(y)
        error = after["lufs_i"] - lufs_target
        overshoot = after["true_peak_dbfs"] - ceiling_dbtp
        if abs(error) <= _PROMISED_TOLERANCE and overshoot <= 0:
            break
        if attempt == 0:  # one corrective pass from a rebuilt bus
            cut = overshoot + _RETRY_MARGIN_DB if overshoot > 0 else 0.0
            limit_ceiling -= cut
            gain_db = _clamp_gain(gain_db - error + cut)  # a lower ceiling also lowers a limited signal's loudness
            bus = _bus_chain(x, out=bus)
    report = {"before": before, "after": after, "gain_db": gain_db, "iterations": iterations,
              "ceiling_db": limit_ceiling}
    if abs(error) > _PROMISED_TOLERANCE or overshoot > 0:
        report["warning"] = (
            f"Could not reach {lufs_target:g} LUFS within 0.5 LU under a {ceiling_dbtp:g} dBTP ceiling; "
            f"the master reads {after['lufs_i']:.1f} LUFS.")
    return y, report


def _clamp_gain(gain_db: float) -> float:
    return float(np.clip(gain_db, -_MAX_GAIN_DB, _MAX_GAIN_DB))
