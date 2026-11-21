"""Synthesized drums and noise textures.

Single-hit functions ``fn(vel, rng, **params) -> float32`` return one hit at
velocity ``vel`` (linear gain), as long as its tail needs. ``DrumKit`` wraps one
of them as an ``Instrument``: each note triggers the hit at ``round(start * 60 /
bpm * SR)``, velocity scales linearly, hits are cut at ``n`` and the output is
exactly ``n`` samples. ``Texture`` renders sustained noise beds (vinyl, tape,
risers) for each note's duration. No per-sample Python loops: the heavy lifting
is in ``osc`` / ``svf`` (numba) and numpy.
"""

from collections.abc import Callable

import numpy as np

from app.composer.score import Note
from app.composer.theory import midi_to_hz
from app.dsp import SR
from app.dsp.core import noise, osc, svf
from app.dsp.synths import _curve, _gain_linear, _span

_DECAY_DB = 60.0  # a ``decay_ms`` is the time the hit takes to fall by this much
_TAIL = 1.2  # hits are rendered for this many decay times
_HAT_RATIOS_HZ = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)  # the 808 hi-hat oscillators
_FADE_S = 0.05  # texture fade in/out


def _time(size: int) -> np.ndarray:
    return np.arange(size, dtype=np.float64) / SR


def _exp_env(t: np.ndarray, decay_ms: float) -> np.ndarray:
    """Exponential decay that is -60 dB after ``decay_ms``."""
    return 10.0 ** (-(_DECAY_DB / 20.0) * t / (decay_ms / 1000.0))


def _size(decay_ms: float) -> int:
    return max(int(_TAIL * decay_ms / 1000.0 * SR), 64)


def _fade_out(x: np.ndarray, samples: int) -> np.ndarray:
    """Linear fade to zero over the last ``samples`` (so a hit never ends on a step)."""
    k = min(samples, x.size)
    x[x.size - k :] *= np.linspace(1.0, 0.0, k, dtype=np.float32)
    return x


# --------------------------------------------------------------------------
# Single hits
# --------------------------------------------------------------------------


def kick(vel: float, rng: np.random.Generator, pitch_start: float, pitch_end: float,
         sweep_ms: float, decay_ms: float, click: float) -> np.ndarray:
    """Sine that sweeps from ``pitch_start`` down to ``pitch_end`` Hz (time constant
    ``sweep_ms``), decays over ``decay_ms`` and has a ``click`` (0-1) noise transient."""
    size = _size(decay_ms)
    t = _time(size)
    freq = pitch_end + (pitch_start - pitch_end) * np.exp(-t / (sweep_ms / 1000.0))
    body = osc("sine", freq, size) * _exp_env(t, decay_ms).astype(np.float32)
    transient = svf(noise(size, rng), 3000.0, 0.7, "hp") * np.exp(-t / 0.0015).astype(np.float32)
    return _fade_out((body + np.float32(click) * transient) * np.float32(vel), int(0.003 * SR))


def snare(vel: float, rng: np.random.Generator, tone_hz: float, tone_decay_ms: float,
          noise_decay_ms: float, noise_hp: float) -> np.ndarray:
    """Body tone (a sine dropping ~25% in pitch) plus high-passed noise rattle."""
    size = _size(max(tone_decay_ms, noise_decay_ms))
    t = _time(size)
    tone = osc("sine", tone_hz * (1.0 + 0.25 * np.exp(-t / 0.012)), size) * _exp_env(t, tone_decay_ms).astype(np.float32)
    rattle = svf(noise(size, rng), noise_hp, 0.7, "hp") * _exp_env(t, noise_decay_ms).astype(np.float32)
    return _fade_out((0.6 * tone + 0.35 * rattle) * np.float32(vel), int(0.003 * SR))


def clap(vel: float, rng: np.random.Generator, spread_ms: float, decay_ms: float) -> np.ndarray:
    """Four band-passed noise bursts ``spread_ms`` apart; the last one rings for ``decay_ms``."""
    size = _size(decay_ms) + int(4 * spread_ms / 1000.0 * SR)
    t = _time(size)
    shaped = svf(noise(size, rng), 1500.0, 0.9, "bp")
    env = np.zeros(size)
    for k in range(4):
        onset = int(k * spread_ms / 1000.0 * SR)
        local = t[: size - onset]
        if k < 3:
            env[onset:] += np.exp(-local / 0.004)  # tight bursts before the body
        else:
            env[onset:] += _exp_env(local, decay_ms)
    return _fade_out(shaped * env.astype(np.float32) * np.float32(0.9 * vel), int(0.003 * SR))


def hat(vel: float, rng: np.random.Generator, open_: bool, decay_ms: float, metallic: bool) -> np.ndarray:
    """Bright hi-hat. ``metallic``: six squares high-passed (otherwise white noise), plus a
    little 3-6 kHz noise for body, all low-passed at 15 kHz so it is bright but not fizzy.
    ``open_`` adds a quick initial drop then a long shimmering ring over ``decay_ms``.

    The squares run at twice the 808 hi-hat frequencies (410-1600 Hz instead of 205-800 Hz)
    so their harmonics fill the band above the 7 kHz high-pass with the 808 ratios intact.
    """
    size = _size(decay_ms)
    t = _time(size)
    if metallic:
        body = sum(osc("square", f * 2.0, size, phase=float(rng.random())) for f in _HAT_RATIOS_HZ) / 6.0
        body = svf(body, 7000.0, 0.7, "hp") + 0.3 * svf(noise(size, rng), 8000.0, 0.7, "hp")
    else:
        body = svf(noise(size, rng), 7000.0, 0.7, "hp")
    body = body + 0.35 * svf(noise(size, rng), 4500.0, 0.8, "bp")
    body = svf(body, 15000.0, 0.7, "lp")
    env = _exp_env(t, decay_ms)
    if open_:
        env = 0.45 * np.exp(-t / 0.02) + 0.55 * env
    return _fade_out(body * env.astype(np.float32) * np.float32(1.4 * vel), int(0.003 * SR))


def bass808(vel: float, rng: np.random.Generator, freq: float, decay_ms: float, drive: float) -> np.ndarray:
    """808 bass: a long decaying sine at ``freq`` Hz with a short pitch drop, saturated by ``drive``."""
    del rng  # fully deterministic
    size = _size(decay_ms)
    t = _time(size)
    tone = osc("sine", freq * (1.0 + 0.6 * np.exp(-t / 0.015)), size) * _exp_env(t, decay_ms).astype(np.float32)
    driven = np.tanh(np.float32(drive) * tone) / np.float32(np.tanh(drive))
    return _fade_out(driven * np.float32(0.9 * vel), int(0.003 * SR))


# --------------------------------------------------------------------------
# Instruments
# --------------------------------------------------------------------------


class DrumKit:
    """One drum piece as an Instrument.

    ``piece_fn(vel, rng, **params)`` is rendered once per variant (unit velocity)
    and cached, so a track with hundreds of hits costs ``variants`` syntheses. Noise
    pieces use several variants (seeded ``[seed, piece key, variant]``) that the notes
    cycle through in order, so repeated hits are not bit-identical (no machine-gun
    effect) while rendering stays deterministic. Give each preset its own ``seed`` so
    different pieces do not share noise. Velocity scales linearly.

    With ``pitched=True`` the note pitch sets the piece's ``freq`` parameter (the 808);
    one hit is cached per pitch, and each note is released over 30 ms at its end or at
    the next note's start, whichever comes first (so staccato lines do not smear while
    long notes keep the long decay). Other pieces ignore pitch and duration. The
    ``gain`` automation is read at each hit's onset; ``cutoff`` is ignored.
    """

    release_s = 0.03

    def __init__(self, piece_fn: Callable[..., np.ndarray], params: dict, pitched: bool = False,
                 seed: int = 1, variants: int = 1):
        if variants < 1:
            raise ValueError("variants must be >= 1")
        self.piece_fn = piece_fn
        self.params = dict(params)
        self.pitched = pitched
        self.seed = seed
        self.variants = variants
        self._cache: dict[tuple[int, int], np.ndarray] = {}

    def _hit(self, pitch: int, variant: int) -> np.ndarray:
        key = (pitch if self.pitched else -1, variant)
        if key not in self._cache:
            params = dict(self.params, freq=midi_to_hz(pitch)) if self.pitched else self.params
            rng = np.random.default_rng([self.seed, key[0] + 1, variant])
            self._cache[key] = self.piece_fn(1.0, rng, **params)
        return self._cache[key]

    def render(
        self, notes: list[Note], bpm: float, n: int, automation: dict[str, np.ndarray] | None = None
    ) -> np.ndarray:
        """Render ``notes`` into exactly ``n`` float32 samples; hits are cut at ``n``."""
        out = np.zeros(n, np.float32)
        gain_c = _curve(automation, "gain", n)
        starts = np.sort([_span(note, bpm)[0] for note in notes])
        for index, note in enumerate(notes):
            start, gate = _span(note, bpm)
            if start >= n:
                continue
            hit = self._hit(note.pitch, index % self.variants)
            length = min(hit.size, n - start)
            amp = np.float32(note.vel)
            if gain_c is not None:
                amp *= np.float32(_gain_linear(gain_c[start : start + 1])[0])
            piece = hit[:length] * amp
            if self.pitched:
                later = starts[starts > start]
                stop = start + gate if later.size == 0 else min(start + gate, int(later[0]))
                rel = int(self.release_s * SR)
                if stop - start + rel < length:
                    piece = piece[: stop - start + rel]
                    _fade_out(piece, rel)
                    length = piece.size
            out[start : start + length] += piece
        return out


class Texture:
    """Noise bed that sounds for each note's duration and ignores pitch.

    ``vinyl_crackle``: sparse random clicks plus a filtered low hiss.
    ``tape_hiss``: pink noise low-passed with a slow wow on the cutoff.
    ``riser``: white noise swept from ~200 Hz to ~8 kHz over the note, rising in
    level, with a tone gliding up beneath it (place it before a drop).
    Each note fades in/out over 50 ms; its random stream depends only on
    (seed, start), so it sounds the same in any context.
    """

    kinds = ("vinyl_crackle", "tape_hiss", "riser")

    def __init__(self, kind: str, seed: int = 1):
        if kind not in self.kinds:
            raise ValueError(f"unknown texture {kind!r}")
        self.kind = kind
        self.seed = seed

    def _vinyl(self, size: int, rng: np.random.Generator) -> np.ndarray:
        clicks = np.zeros(size, np.float32)
        count = max(int(8 * size / SR), 1)  # ~8 pops per second
        clicks[rng.integers(0, size, count)] = (rng.random(count) ** 3 * rng.choice([-1.0, 1.0], count)).astype(np.float32)
        pops = svf(clicks, 3500.0, 0.8, "bp")
        pops *= np.float32(0.7 / (np.abs(pops).max() + 1e-9))
        hiss = svf(noise(size, rng, "pink"), 2500.0, 0.7, "lp")
        return pops + np.float32(0.03) * hiss

    def _tape(self, size: int, rng: np.random.Generator) -> np.ndarray:
        wow = 1.0 + 0.35 * np.sin(2 * np.pi * 0.4 * _time(size) + 2 * np.pi * rng.random())
        hiss = svf(noise(size, rng, "pink"), 5000.0 * wow, 0.7, "lp")
        return hiss * np.float32(0.12 / (np.sqrt(np.mean(hiss.astype(np.float64) ** 2)) + 1e-9))

    def _riser(self, size: int, rng: np.random.Generator) -> np.ndarray:
        t = _time(size)
        rise = t / t[-1] if size > 1 else t
        sweep = svf(noise(size, rng), 200.0 * 40.0**rise, 2.0, "lp")  # 200 Hz -> 8 kHz
        tone = osc("triangle", 200.0 * 8.0**rise, size) * np.float32(0.25)
        out = (sweep + tone) * (0.1 + 0.9 * rise**2).astype(np.float32)
        return out * np.float32(0.6 / (np.abs(out).max() + 1e-9))

    def render(
        self, notes: list[Note], bpm: float, n: int, automation: dict[str, np.ndarray] | None = None
    ) -> np.ndarray:
        """Render ``notes`` into exactly ``n`` float32 samples."""
        out = np.zeros(n, np.float32)
        gain_c = _curve(automation, "gain", n)
        make = {"vinyl_crackle": self._vinyl, "tape_hiss": self._tape, "riser": self._riser}[self.kind]
        for note in notes:
            start, gate = _span(note, bpm)
            size = min(gate, n - start)
            if start >= n or size < 2:
                continue
            sig = make(size, np.random.default_rng([self.seed, start])) * np.float32(note.vel)
            fade = min(int(_FADE_S * SR), size // 2)
            sig[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            _fade_out(sig, fade)
            if gain_c is not None:
                sig = sig * _gain_linear(gain_c[start : start + size]).astype(np.float32)
            out[start : start + size] += sig
        return out
