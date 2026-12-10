"""Renderer: a ``Score`` becomes stems, a mix bus, a master and the files the page serves.

``DSPRenderer`` streams (the lean layout of the render budget note,
``docs/superpowers/notes/2026-11-21-render-budget.md``): it renders one track at a
time as mono float32, runs its insert chain, writes its 16-bit FLAC, folds it into
the stereo ``mix`` with a constant-power pan and into the mono reverb and delay send
buses, and frees it before the next track. Only one stem is ever alive. The kick goes
first so its ``duck_envelope`` can sidechain the tracks whose preset asks for it.

Gain staging: every stem is set to its role's loudness (``ROLE_CHAIN``, gated
LUFS), then ``TrackSpec.gain_db`` is added, and the summed mix is set to
``PREMASTER_LUFS`` integrated (BS.1770, gated) before the master, which brings it to
the genre's loudness target. Only a -1 dBFS sample-peak guard may set it lower.
"""

import math
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf
from scipy.signal import sosfilt

from app.composer.genres import GENRES
from app.composer.score import BEATS_PER_BAR, Score, ScoreTrack
from app.dsp import SR
from app.dsp.core import biquad
from app.dsp.effects import compressor, delay, duck_envelope, fdn_reverb, saturate
from app.dsp.master import _SILENCE_LUFS, limiter, master, measure
from app.dsp.presets import PRESET_META, PRESETS
from app.render.quality import Quality

Band = tuple[str, float, float, float]  # (kind, f0_hz, gain_db, q), see ``biquad``


@dataclass(frozen=True)
class RoleChain:
    """Insert chain, level and sends of one role.

    ``level_db`` is where the finished stem sits: its gated integrated loudness
    (BS.1770, LUFS, which skips the silent parts) before ``TrackSpec.gain_db`` and
    ``STEM_TRIM_DB``. The raw stem is first set to that RMS so the compressor's
    threshold, ``comp = (threshold above level_db, ratio, attack_ms, release_ms)``,
    means the same for every preset. ``limit_db`` is how far a gain-based look-ahead
    peak limiter (``_limit_peaks``) takes the stem's loudest peak down, so hits and
    plucked attacks keep their shape while leaving the master less to limit; nothing
    is waveshaped except a preset's own ``saturation_db``. With ``limit_typical``
    (the drums) it takes the *typical* hit down by that much instead, so an accent or
    fill that stands above the rest meets the same ceiling. Tonal parts keep the
    loudest-peak reference: clamping every note lets the 40 ms release swell the
    decays back up, which would flatten the bass under the kick's sidechain. Sends are absolute linear
    amounts (0-1) into the reverb and delay buses, post-fader; a ``reverb_send``
    automation replaces ``reverb_send`` (see ``automation_curve``).
    """

    level_db: float
    eq: tuple[Band, ...]
    comp: tuple[float, float, float, float] | None
    reverb_send: float
    delay_send: float
    limit_db: float = 0.0
    limit_typical: bool = False


# Levels are gated loudness (LUFS) before gain_db and the trim. Drums and the parts with
# sharp attacks have no compressor: its 10 ms RMS detector lets the attack through and
# squashes the body, which raises the peak-to-loudness ratio the master has to limit.
ROLE_CHAIN: dict[str, RoleChain] = {
    "kick": RoleChain(-10.85, (("hp", 30.0, 0.0, 0.707), ("peak", 100.0, 3.0, 1.0), ("peak", 350.0, -3.0, 1.2)),
                      None, 0.0, 0.0, 6.0, True),
    "bass": RoleChain(-12.0, (("hp", 35.0, 0.0, 0.707), ("peak", 250.0, -2.0, 1.0)), None, 0.0, 0.0, 8.0),
    "snare": RoleChain(-14.3, (("hp", 100.0, 0.0, 0.707), ("peak", 200.0, 4.0, 1.0)), None, 0.15, 0.0, 6.0, True),
    "clap": RoleChain(-14.25, (("hp", 200.0, 0.0, 0.707),), None, 0.2, 0.05, 6.0, True),
    "hat_closed": RoleChain(-17.8, (("hp", 500.0, 0.0, 0.707),), None, 0.05, 0.0, 6.0, True),
    "hat_open": RoleChain(-18.0, (("hp", 400.0, 0.0, 0.707),), None, 0.1, 0.0, 6.0, True),
    "pad": RoleChain(-10.0, (("hp", 150.0, 0.0, 0.707), ("peak", 400.0, -2.0, 1.0)),
                     (0.0, 2.0, 30.0, 250.0), 0.35, 0.0, 2.0),
    "keys": RoleChain(-13.0, (("hp", 120.0, 0.0, 0.707),), None, 0.25, 0.1, 4.0),
    "lead": RoleChain(-11.0, (("hp", 200.0, 0.0, 0.707), ("peak", 3000.0, 1.5, 1.0)), None, 0.2, 0.18, 6.0),
    "pluck": RoleChain(-14.0, (("hp", 150.0, 0.0, 0.707),), None, 0.2, 0.15, 4.0),
    "texture": RoleChain(-14.0, (("hp", 200.0, 0.0, 0.707),), None, 0.1, 0.0, 6.0),
    "fx": RoleChain(-18.0, (("hp", 150.0, 0.0, 0.707),), None, 0.3, 0.1, 3.0),
}
_DEFAULT_CHAIN = ROLE_CHAIN["keys"]


@dataclass(frozen=True)
class GenreFx:
    """Shared effects of a genre: reverb decay, delay time and feedback, kick ducking."""

    reverb_decay_s: float  # capped by ``Quality.reverb_max_s``
    delay_beats: float  # 0.75 = dotted eighth, 0.5 = eighth
    delay_feedback: float
    duck_db: float  # 0: no sidechain
    duck_release_ms: float


GENRE_FX: dict[str, GenreFx] = {
    "house": GenreFx(1.8, 0.75, 0.35, 8.0, 150.0),
    "dnb": GenreFx(1.4, 0.5, 0.3, 8.0, 120.0),
    "synthwave": GenreFx(2.5, 0.75, 0.4, 7.0, 150.0),
    "trap": GenreFx(1.6, 0.5, 0.3, 9.0, 130.0),
    "lofi": GenreFx(1.5, 0.5, 0.3, 0.0, 150.0),
    "ambient": GenreFx(4.0, 0.75, 0.45, 0.0, 150.0),
}
_DEFAULT_FX = GenreFx(1.6, 0.75, 0.35, 0.0, 150.0)

STEM_TRIM_DB = -12.0  # every stem sits this far below its role level, so the sum has headroom
PREMASTER_LUFS = -20.0  # the summed mix is set to this integrated loudness before the master...
MIX_PEAK_DB = -1.0  # ...unless that would put its sample peak above this (the premaster is 16 bit)
_SATURATION_MIX = 0.6
_STEM_LOOKAHEAD_MS = 3.0  # per-stem peak limiter (see ``_limit_peaks``)
_STEM_RELEASE_MS = 40.0
_PEAK_WINDOW_S = 0.05  # see ``_typical_peak``
_PEAK_RANGE_DB = 20.0
_PEAK_PERCENTILE = 50.0
_SATURATION_PEAK = 10.0 ** (-3.0 / 20.0)  # stems are saturated with their peak here (<= ~2 dB of squash)
_DUCK_STEP = 64  # the duck envelope is kept as its minimum over every 64 samples
_REVERB = {"predelay_ms": 20.0, "damping": 0.45, "size": 1.0}
_DELAY_FILTER = {"hp": 300.0, "lp": 4500.0}
_FX_CHUNK_S = 15.0  # reverb and delay run on chunks this long (overlap-add of their tails)
_ACTIVE_BLOCK_S = 0.1  # RMS block for the "active part" of a stem
_ACTIVE_RANGE_DB = 30.0  # blocks within this of the loudest one count as active
_MAX_TAIL_S = 2.0
_DURATION_TOLERANCE_S = 3.0
_TAIL_MARGIN_S = 0.25
_BLOCK = 1 << 16  # samples processed at a time by the streaming helpers
_PEAK_FLOOR_DB = -120.0


@dataclass
class RenderResult:
    """Files of a rendered song and its report.

    ``stems`` maps track id to a mono 16-bit FLAC; ``report`` holds ``master`` (the
    ``master()`` report), ``stems`` (``[{id, role, preset, peak_db, rms_db}]``),
    ``premaster_lufs``, ``premaster_rms_db``, ``render_seconds`` and the ``quality`` profile name.
    """

    mix_wav: Path
    mix_mp3: Path
    premaster_flac: Path
    stems: dict[str, Path]
    report: dict


class Renderer(Protocol):
    """Turns a score into audio files under ``out_dir``, reporting progress."""

    def render(self, score: Score, out_dir: Path, progress: Callable[[str, float], None]) -> RenderResult:
        """Render ``score``; ``progress(stage, fraction)`` is called as it goes."""


# --------------------------------------------------------------------------
# Timing and automation
# --------------------------------------------------------------------------


def _beat_to_sample(beat: float, bpm: float) -> int:
    """Same rounding as the instruments' note onsets."""
    return round(beat * 60.0 / bpm * SR)


def tail_seconds(bpm: float) -> float:
    """Tail (s) added after the score: up to 2 s, as much as keeps the song within 3 s.

    The composer fits the song to whole bars, so the score can run up to half a bar
    past the requested duration; the tail takes what is left of the 3 s tolerance
    (minus a small margin), and never less than 0.5 s for the fade-out.
    """
    half_bar = 0.5 * BEATS_PER_BAR * 60.0 / bpm
    return float(np.clip(_DURATION_TOLERANCE_S - half_bar - _TAIL_MARGIN_S, 0.5, _MAX_TAIL_S))


def _section_spans(score: Score) -> list[tuple[str, int, int]]:
    """(name, first sample, end sample) of each section, laid out back to back in 4/4."""
    spans, beat = [], 0.0
    for sec in score.sections:
        end = beat + sec.bars * BEATS_PER_BAR
        spans.append((sec.name, _beat_to_sample(beat, score.bpm), _beat_to_sample(end, score.bpm)))
        beat = end
    return spans


def automation_curve(score: Score, track_id: str, param: str, n: int, default: float) -> np.ndarray | None:
    """Per-sample float32 curve of ``n`` samples for one track parameter, or None.

    Each matching ``Automation`` ramps linearly from ``start`` to ``end`` over every
    occurrence of its section. The parameter is ``default`` until the first ramp.
    After a ramp its ``end`` is held through the following sections whose energy is at
    most that of the section the ramp ended in (an outro's darkening carries into the
    ending); the first louder section returns it to ``default`` until the next ramp
    (a break's reverb or an intro's filter does not leak into the drop). The tail
    after the last section continues its state. None when the track has no
    automation of that parameter (nothing to allocate). Values are 0-1: for
    ``cutoff`` and ``gain`` see ``Instrument.render``; ``reverb_send`` is the
    absolute linear send into the reverb bus.
    """
    ramps = {a.section: (a.start, a.end) for a in score.automations if a.track == track_id and a.param == param}
    if not ramps:
        return None
    curve = np.full(n, default, np.float32)
    held, held_energy = default, math.inf  # the value carried on, and the energy it may carry into
    hi = 0
    for sec, (name, lo, hi) in zip(score.sections, _section_spans(score)):
        if lo >= n:
            break
        if name in ramps:
            start, end = ramps[name]
            curve[lo:min(hi, n)] = np.linspace(start, end, hi - lo, dtype=np.float32)[:min(hi, n) - lo]
            held, held_energy = end, sec.energy
        elif sec.energy <= held_energy:
            curve[lo:min(hi, n)] = held
        else:
            held, held_energy = default, math.inf
    curve[min(hi, n):] = held
    return curve


# --------------------------------------------------------------------------
# Streaming helpers (in place, block by block: no stem-sized temporaries)
# --------------------------------------------------------------------------


def _block_power(x: np.ndarray, size: int) -> np.ndarray:
    """Mean square of consecutive ``size``-sample blocks of a mono signal (float64)."""
    count = -(-len(x) // size)
    power = np.empty(count)
    for b in range(count):
        seg = x[b * size:(b + 1) * size].astype(np.float64)
        power[b] = float(np.dot(seg, seg)) / len(seg)
    return power


def active_rms(x: np.ndarray) -> float:
    """RMS over the blocks within 30 dB of the loudest 100 ms block (0 for silence)."""
    power = _block_power(x, int(_ACTIVE_BLOCK_S * SR))
    top = float(np.max(power, initial=0.0))
    if top <= 1e-20:
        return 0.0
    return math.sqrt(float(power[power >= top * 10.0 ** (-_ACTIVE_RANGE_DB / 10.0)].mean()))


def _rms(x: np.ndarray) -> float:
    """Plain RMS of a mono or stereo signal, summed block by block in float64."""
    total = 0.0
    for lo in range(0, len(x), _BLOCK):
        seg = x[lo:lo + _BLOCK].astype(np.float64)
        total += float(np.vdot(seg, seg))
    return math.sqrt(total / max(x.size, 1))


def _db(value: float, floor: float = _PEAK_FLOOR_DB) -> float:
    return floor if value <= 0 else max(floor, 20.0 * math.log10(value))


def _eq_in_place(x: np.ndarray, bands: tuple[Band, ...]) -> None:
    """Biquad chain over a mono signal block by block, filter state carried across blocks."""
    if not bands:
        return
    sos = np.vstack([biquad(kind, f0, gain_db, q) for kind, f0, gain_db, q in bands])
    zi = np.zeros((len(sos), 2))
    for lo in range(0, len(x), _BLOCK):
        y, zi = sosfilt(sos, x[lo:lo + _BLOCK], zi=zi)
        x[lo:lo + _BLOCK] = y


def _saturate_in_place(x: np.ndarray, drive_db: float) -> None:
    """``saturate`` with the stem's peak at -3 dBFS, so the drive warms the body without
    flattening the transients. Memoryless, so block by block equals one pass."""
    peak = _peak(x)
    if peak <= 0:
        return
    x *= np.float32(_SATURATION_PEAK / peak)
    for lo in range(0, len(x), _BLOCK):
        x[lo:lo + _BLOCK] = saturate(x[lo:lo + _BLOCK], drive_db, _SATURATION_MIX)


def _typical_peak(x: np.ndarray) -> float:
    """The level of a stem's typical loud event: the median of its 50 ms window peaks,
    over the windows within 20 dB of the loudest one (0 for silence)."""
    size = int(_PEAK_WINDOW_S * SR)
    count = len(x) // size
    if count == 0:
        return _peak(x)
    peaks = np.abs(x[:count * size]).reshape(count, size).max(axis=1)
    loud = peaks[peaks >= peaks.max() * 10.0 ** (-_PEAK_RANGE_DB / 20.0)]
    return float(np.percentile(loud, _PEAK_PERCENTILE)) if loud.size else 0.0


def _limit_peaks(x: np.ndarray, cut_db: float, typical: bool = False) -> None:
    """Take a stem's peaks ``cut_db`` down with the master's look-ahead limiter
    (sample-peak detection, 3 ms look-ahead, 40 ms release), in place.

    The ceiling sits ``cut_db`` under the stem's loudest peak or, with ``typical``,
    under its typical loud event (``_typical_peak``): then every hit loses about that
    much and the rare accent or fill that stands above the rest is brought to the
    same ceiling instead of setting it. The limiter only
    moves a smooth gain, so a hit keeps its waveform (no clipping); the safety clip it
    ends with sits above its detection ceiling and does not act.
    """
    reference = _typical_peak(x) if typical else _peak(x)
    if cut_db <= 0 or reference <= 0:
        return
    column = x.reshape(-1, 1)
    limiter(column, _db(reference) - cut_db, lookahead_ms=_STEM_LOOKAHEAD_MS, release_ms=_STEM_RELEASE_MS,
            oversample=1, out=column)


def _loudness(x: np.ndarray) -> float:
    """Gated integrated loudness (LUFS) of a mono stem: the level of its active part."""
    return measure(x.reshape(-1, 1), detailed=False)["lufs_i"]


def _peak(x: np.ndarray) -> float:
    return max((float(np.abs(x[lo:lo + _BLOCK]).max()) for lo in range(0, len(x), _BLOCK)), default=0.0)


def _apply_duck(x: np.ndarray, duck: np.ndarray) -> None:
    """Multiply by a duck envelope kept every ``_DUCK_STEP`` samples, interpolated per block."""
    points = np.arange(len(duck)) * _DUCK_STEP
    for lo in range(0, len(x), _BLOCK):
        seg = x[lo:lo + _BLOCK]
        seg *= np.interp(np.arange(lo, lo + len(seg)), points, duck).astype(np.float32)


def _write_pcm16(path: Path, x: np.ndarray, fmt: str) -> None:
    """Write mono ``(n,)`` or stereo ``(n, 2)`` float32 as 16-bit PCM, clipped to +-1."""
    channels = 1 if x.ndim == 1 else x.shape[1]
    with sf.SoundFile(path, "w", SR, channels, "PCM_16", format=fmt) as out:
        for lo in range(0, len(x), _BLOCK):
            out.write(np.clip(x[lo:lo + _BLOCK], -1.0, 1.0))


def _fold_in(stem: np.ndarray, pan: float, mix: np.ndarray, sends: list[tuple[np.ndarray, float | np.ndarray]]) -> None:
    """Add a mono stem to the stereo mix (constant-power pan) and to the mono send buses.

    Each send is ``(bus, amount)``, the amount a scalar or a per-sample curve.
    """
    theta = (float(np.clip(pan, -1.0, 1.0)) + 1.0) * math.pi / 4.0
    left, right = np.float32(math.cos(theta)), np.float32(math.sin(theta))
    for lo in range(0, len(stem), _BLOCK):
        seg = stem[lo:lo + _BLOCK]
        mix[lo:lo + _BLOCK, 0] += seg * left
        mix[lo:lo + _BLOCK, 1] += seg * right
        for bus, amount in sends:
            if isinstance(amount, np.ndarray):
                bus[lo:lo + _BLOCK] += seg * amount[lo:lo + _BLOCK]
            elif amount > 0:
                bus[lo:lo + _BLOCK] += seg * np.float32(amount)


def _overlap_add(effect: Callable[[np.ndarray], np.ndarray], bus: np.ndarray, mix: np.ndarray, tail_s: float) -> None:
    """Add ``effect(bus)`` (a linear, time-invariant stereo effect) into ``mix`` in chunks.

    Each chunk is run from silence with ``tail_s`` of zeros after it and its output
    added at its place, so the sum equals one pass over the whole bus up to the tail
    cut (``tail_s`` is past the effect's -60 dB point). Only a chunk is ever in stereo.
    """
    n, step, tail = len(bus), int(_FX_CHUNK_S * SR), int(tail_s * SR)
    for lo in range(0, n, step):
        hi = min(lo + step, n)
        if not np.any(bus[lo:hi]):
            continue
        end = min(hi + tail, n)
        chunk = np.zeros((end - lo, 2), np.float32)
        chunk[:hi - lo, 0] = bus[lo:hi]
        chunk[:hi - lo, 1] = bus[lo:hi]
        mix[lo:end] += effect(chunk)


def _delay_tail_s(bpm: float, fx: GenreFx) -> float:
    """Time for the delay's repeats to fall 60 dB."""
    repeats = math.ceil(3.0 / -math.log10(fx.delay_feedback)) + 1
    return repeats * fx.delay_beats * 60.0 / bpm


# --------------------------------------------------------------------------
# MP3
# --------------------------------------------------------------------------

_MP3_MAX_KBPS, _MP3_MIN_KBPS = 320, 32


def _encode_with_soundfile(src: Path, dst: Path, bitrate_kbps: int) -> None:
    """Constant-bitrate MP3 through libsndfile (1.1+), streamed block by block.

    libsndfile maps ``compression_level`` 0..1 linearly onto 320..32 kbps.
    """
    level = (_MP3_MAX_KBPS - bitrate_kbps) / (_MP3_MAX_KBPS - _MP3_MIN_KBPS)
    with sf.SoundFile(src) as fin, sf.SoundFile(
            dst, "w", fin.samplerate, fin.channels, "MPEG_LAYER_III", format="MP3",
            compression_level=float(np.clip(level, 0.0, 1.0)), bitrate_mode="CONSTANT") as fout:
        for block in fin.blocks(_BLOCK, dtype="float32"):
            fout.write(block)


def encode_mp3(src: Path, dst: Path, bitrate_kbps: int = 192) -> Path:
    """Encode an audio file to constant-bitrate MP3 with soundfile, or ffmpeg if that fails."""
    src, dst = Path(src), Path(dst)
    try:
        _encode_with_soundfile(src, dst, bitrate_kbps)
    except (RuntimeError, OSError, ValueError, TypeError) as exc:
        dst.unlink(missing_ok=True)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("MP3 encoding failed and ffmpeg is not installed") from exc
        subprocess.run([ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-i", str(src),
                        "-codec:a", "libmp3lame", "-b:a", f"{bitrate_kbps}k", str(dst)],
                       check=True, capture_output=True)
    return dst


# --------------------------------------------------------------------------
# Renderer
# --------------------------------------------------------------------------


def _chain(track: ScoreTrack) -> RoleChain:
    role = track.spec.role
    if role not in ROLE_CHAIN and track.spec.preset in PRESET_META:
        role = PRESET_META[track.spec.preset].role_hint
    return ROLE_CHAIN.get(role, _DEFAULT_CHAIN)


def _is_kick(track: ScoreTrack) -> bool:
    meta = PRESET_META.get(track.spec.preset)
    return track.spec.role == "kick" or (meta is not None and meta.role_hint == "kick")


def _stem_filename(track_id: str, taken: set[str]) -> str:
    """A safe, unique file name for a track id (ids may come from the model)."""
    base = re.sub(r"[^A-Za-z0-9_-]", "_", track_id)[:64] or "track"
    name, k = base, 2
    while name in taken:
        name, k = f"{base}_{k}", k + 1
    taken.add(name)
    return f"{name}.flac"


class DSPRenderer:
    """Renders a score with the app's own synths and effects (see the module docstring)."""

    def __init__(self, quality: Quality):
        self.quality = quality

    def _stage(self, track: ScoreTrack, score: Score, n: int, duck: np.ndarray | None) -> np.ndarray:
        """Render one track and run its insert chain; returns the staged mono stem."""
        spec = track.spec
        if spec.preset not in PRESETS:
            raise ValueError(f"track {spec.id!r}: unknown preset {spec.preset!r}")
        meta = PRESET_META[spec.preset]
        chain = _chain(track)
        automation = {}
        for param in ("cutoff", "gain"):
            curve = automation_curve(score, spec.id, param, n, default=1.0)
            if curve is not None:
                automation[param] = curve
        x = PRESETS[spec.preset](self.quality).render(track.notes, score.bpm, n, automation or None)
        del automation
        level = active_rms(x)
        if level <= 0.0:
            return x
        x *= np.float32(10.0 ** (chain.level_db / 20.0) / level)
        _eq_in_place(x, chain.eq)
        if chain.comp is not None:
            above, ratio, attack, release = chain.comp
            compressor(x, chain.level_db + above, ratio, attack, release, out=x)
        if meta.saturation_db > 0:
            _saturate_in_place(x, meta.saturation_db)
        _limit_peaks(x, chain.limit_db, chain.limit_typical)
        if duck is not None and meta.duck:
            _apply_duck(x, duck)  # before the level is set: a ducked part still sits at its level
        loudness = _loudness(x)
        if loudness > _SILENCE_LUFS:
            x *= np.float32(10.0 ** ((chain.level_db + spec.gain_db + STEM_TRIM_DB - loudness) / 20.0))
        return x

    def render(self, score: Score, out_dir: Path, progress: Callable[[str, float], None]) -> RenderResult:
        """Render, mix, master and encode ``score`` into ``out_dir``.

        Files: ``stems/<id>.flac`` (mono, 16 bit), ``premaster.flac``, ``mix.wav``
        (16 bit) and ``mix.mp3`` (192 kbps). ``progress`` gets ``rendering:<id>`` per
        track (kick first), then ``mixing``, ``mastering`` and ``encoding``, with the
        overall fraction done. Raises ValueError for a score with no length.
        """
        started = time.perf_counter()
        score_n = _beat_to_sample(score.total_beats, score.bpm) if score.bpm > 0 else 0
        if score_n <= 0:
            raise ValueError("the score is empty: nothing to render")
        genre = GENRES.get(score.genre or "")
        fx = GENRE_FX.get(score.genre or "", _DEFAULT_FX)
        tail_n = int(tail_seconds(score.bpm) * SR)
        n = score_n + tail_n
        out_dir = Path(out_dir)
        stem_dir = out_dir / "stems"
        stem_dir.mkdir(parents=True, exist_ok=True)

        kicks = [t for t in score.tracks if _is_kick(t)]
        order = kicks[:1] + [t for t in score.tracks if t is not (kicks[0] if kicks else None)]
        wants_duck = fx.duck_db > 0 and any(
            PRESET_META.get(t.spec.preset) and PRESET_META[t.spec.preset].duck for t in order[1:])

        mix = np.zeros((n, 2), np.float32)
        rev_bus = np.zeros(n, np.float32)
        dly_bus = np.zeros(n, np.float32)
        duck = None
        stems: dict[str, Path] = {}
        stem_report = []
        taken: set[str] = set()
        for index, track in enumerate(order):
            spec = track.spec
            progress(f"rendering:{spec.id}", 0.7 * index / len(order))
            stem = self._stage(track, score, n, duck)
            if index == 0 and kicks and wants_duck:
                duck = np.minimum.reduceat(duck_envelope(stem, fx.duck_db, fx.duck_release_ms),
                                           np.arange(0, n, _DUCK_STEP))
            path = stem_dir / _stem_filename(spec.id, taken)
            _write_pcm16(path, stem, "FLAC")
            stems[spec.id] = path
            stem_report.append({"id": spec.id, "role": spec.role, "preset": spec.preset,
                                "peak_db": round(_db(_peak(stem)), 2),
                                "rms_db": round(_db(active_rms(stem)), 2)})
            chain = _chain(track)
            send = automation_curve(score, spec.id, "reverb_send", n, default=chain.reverb_send)
            _fold_in(stem, spec.pan, mix, [(rev_bus, chain.reverb_send if send is None else send),
                                           (dly_bus, chain.delay_send)])
            del stem, send
        del duck

        progress("mixing", 0.75)
        bpm = score.bpm
        _overlap_add(lambda c: delay(c, bpm, fx.delay_beats, fx.delay_feedback, **_DELAY_FILTER),
                     dly_bus, mix, _delay_tail_s(bpm, fx))
        del dly_bus
        decay = min(fx.reverb_decay_s, self.quality.reverb_max_s)
        _overlap_add(lambda c: fdn_reverb(c, decay, n_lines=self.quality.reverb_lines, **_REVERB),
                     rev_bus, mix, decay + 0.25)
        del rev_bus
        mix[score_n:] *= np.cos(np.linspace(0.0, math.pi / 2.0, tail_n, dtype=np.float32))[:, None]
        loudness, peak = measure(mix, detailed=False)["lufs_i"], _peak(mix)
        if peak > 0 and loudness > _SILENCE_LUFS:
            gain_db = min(PREMASTER_LUFS - loudness, MIX_PEAK_DB - _db(peak))
            mix *= np.float32(10.0 ** (gain_db / 20.0))
            loudness += gain_db
        premaster = out_dir / "premaster.flac"
        _write_pcm16(premaster, mix, "FLAC")
        premaster_rms_db = round(_db(_rms(mix)), 2)

        progress("mastering", 0.8)
        lufs = genre.lufs_target if genre else -14.0
        ceiling = genre.true_peak_ceiling if genre else -1.0
        mastered, master_report = master(mix, lufs, ceiling, self.quality.limiter_oversample)
        del mix

        progress("encoding", 0.9)
        mix_wav = out_dir / "mix.wav"
        _write_pcm16(mix_wav, mastered, "WAV")
        del mastered
        mix_mp3 = encode_mp3(mix_wav, out_dir / "mix.mp3")
        report = {"master": master_report, "stems": stem_report, "premaster_lufs": round(loudness, 2),
                  "premaster_rms_db": premaster_rms_db,
                  "render_seconds": round(time.perf_counter() - started, 2), "quality": self.quality.name}
        return RenderResult(mix_wav, mix_mp3, premaster, stems, report)
