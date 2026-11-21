"""Instruments: subtractive, FM and Karplus-Strong synthesis.

Every instrument renders a list of ``Note`` (start/dur in beats) into a mono
float32 buffer of exactly ``n`` samples:

* a note starts at ``round(start * 60 / bpm * SR)``, is gated for ``dur`` beats
  and then rings through its release tail; tails past ``n`` are cut and notes
  starting at or after ``n`` are skipped;
* notes are polyphonic (each is rendered on its own, then summed) and velocity
  scales amplitude linearly;
* the output is not normalised: one note at velocity 1 peaks at roughly <= 1.

Automation curves are per-sample float arrays of length ``n`` in 0-1:

* ``gain``: 0 -> -40 dB ... 1 -> 0 dB (linear in dB), multiplies the note;
* ``cutoff``: brightness. See each class for how it is applied.
"""

from typing import Literal, Protocol

import numpy as np
from numba import njit

from app.composer.score import Note
from app.composer.theory import midi_to_hz
from app.dsp import SR
from app.dsp.core import Shape, adsr, osc, svf

Env = tuple[float, float, float, float]
GAIN_FLOOR_DB = -40.0
_CUTOFF_RATIO = 16000.0 / 80.0
_ENV_OCTAVES = 4.0  # octaves a full-scale filter envelope opens the cutoff by


class Instrument(Protocol):
    """Anything that turns notes into a mono float32 buffer of ``n`` samples."""

    def render(
        self, notes: list[Note], bpm: float, n: int, automation: dict[str, np.ndarray] | None = None
    ) -> np.ndarray:
        """Render ``notes`` at ``bpm`` into exactly ``n`` samples."""


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------


def _span(note: Note, bpm: float) -> tuple[int, int]:
    """(start sample, gate length in samples) of a note."""
    spb = 60.0 / bpm * SR
    return round(note.start * spb), max(round(note.dur * spb), 0)


def _cutoff_multiplier(curve: np.ndarray) -> np.ndarray:
    """Cutoff automation 0-1 -> factor ``(16000/80) ** (c - 1)``.

    The curve maps onto an absolute 80 Hz ... 16 kHz range on a log scale; as a
    multiplier on the base cutoff, 1 keeps it and 0 divides it by 200.
    """
    return _CUTOFF_RATIO ** (np.clip(curve, 0.0, 1.0) - 1.0)


def _gain_linear(curve: np.ndarray) -> np.ndarray:
    """Gain automation 0-1 -> linear amplitude, -40 dB ... 0 dB."""
    return 10.0 ** ((GAIN_FLOOR_DB * (1.0 - np.clip(curve, 0.0, 1.0))) / 20.0)


def _curve(automation: dict[str, np.ndarray] | None, name: str, n: int) -> np.ndarray | None:
    if not automation or name not in automation:
        return None
    c = np.asarray(automation[name], np.float64)
    if c.shape != (n,):
        raise ValueError(f"automation {name!r} must have length n={n}")
    return c


def _check_env(env: Env) -> Env:
    if len(env) != 4 or min(env) < 0:
        raise ValueError("an envelope is (attack, decay, sustain, release), all >= 0")
    return env


def _tail(release_s: float) -> int:
    return int(np.ceil(release_s * SR))


# --------------------------------------------------------------------------
# Subtractive
# --------------------------------------------------------------------------


class Subtractive:
    """Classic analogue-style voice: detuned oscillators -> low-pass -> amp.

    Each entry of ``osc_shapes`` (saw/square/triangle/sine) is a layer; each
    layer has ``unison`` voices spread symmetrically over +-``detune_cents``
    with random start phases drawn from a fixed per-instance seed (deterministic),
    normalised by 1/sqrt(unison). The sum goes through a resonant low-pass
    (``cutoff`` Hz, resonance ``q``) whose cutoff is opened by ``filt_env``
    (an ADSR) by up to ``env_amount * 4`` octaves, then through ``amp_env``.
    Envelopes are ``(attack_s, decay_s, sustain, release_s)``.

    ``glide`` > 0 (seconds) makes the instrument monophonic-legato: a note that
    starts while the previous one is still gated glides to the new pitch
    exponentially over ``glide`` seconds, without retriggering the envelopes.

    The ``cutoff`` automation multiplies the cutoff by ``200 ** (c - 1)``
    (c = 1 keeps it, c = 0.1 is ~0.8% of it); ``gain`` is as in the module
    docstring.
    """

    def __init__(
        self,
        osc_shapes: list[Shape],
        unison: int,
        detune_cents: float,
        cutoff: float,
        env_amount: float,
        q: float,
        amp_env: Env,
        filt_env: Env,
        glide: float = 0.0,
        seed: int = 1,
    ):
        if not osc_shapes or unison < 1 or q <= 0 or cutoff <= 0 or glide < 0:
            raise ValueError("need >= 1 oscillator and unison, q > 0, cutoff > 0, glide >= 0")
        self.osc_shapes = list(osc_shapes)
        self.unison = int(unison)
        self.detune_cents = float(detune_cents)
        self.cutoff = float(cutoff)
        self.env_amount = float(env_amount)
        self.q = float(q)
        self.amp_env = _check_env(amp_env)
        self.filt_env = _check_env(filt_env)
        self.glide = float(glide)
        self.seed = seed

    def _chains(self, notes: list[Note], bpm: float, n: int):
        """Group notes into voices: (start, gate_n, [(offset, hz, vel), ...]).

        Without glide each note is its own chain; with glide, notes that start
        before the chain's gate ends join it (legato).
        """
        timed = sorted((_span(x, bpm) + (x,) for x in notes), key=lambda t: t[0])
        chains: list[list] = []
        for s, g, note in timed:
            if s >= n:
                continue
            if self.glide > 0 and chains and s < chains[-1][0] + chains[-1][1]:
                chain = chains[-1]
                chain[1] = max(chain[1], s + g - chain[0])
                chain[2].append((s - chain[0], midi_to_hz(note.pitch), note.vel))
            else:
                chains.append([s, g, [(0, midi_to_hz(note.pitch), note.vel)]])
        return chains

    def _trajectory(self, segments, length: int) -> tuple[np.ndarray, np.ndarray]:
        """Per-sample pitch (Hz) and velocity of a chain, with exponential glide."""
        freq = np.empty(length)
        vel = np.empty(length)
        tau = max(self.glide * SR / 4.0, 1e-9)  # ~98% of the way after ``glide`` seconds
        for i, (off, hz, v) in enumerate(segments):
            end = segments[i + 1][0] if i + 1 < len(segments) else length
            end = min(end, length)
            if off >= end:
                continue
            t = np.arange(end - off)
            if i == 0 or self.glide <= 0:
                freq[off:end] = hz
            else:
                start_log = np.log(freq[off - 1])
                freq[off:end] = np.exp(np.log(hz) + (start_log - np.log(hz)) * np.exp(-(t + 1) / tau))
            vel[off:end] = v
        return freq, vel

    def render(
        self, notes: list[Note], bpm: float, n: int, automation: dict[str, np.ndarray] | None = None
    ) -> np.ndarray:
        """Render ``notes`` into ``n`` float32 samples (see the module docstring)."""
        out = np.zeros(n, np.float32)
        cutoff_c = _curve(automation, "cutoff", n)
        gain_c = _curve(automation, "gain", n)
        cents = np.linspace(-self.detune_cents, self.detune_cents, self.unison) if self.unison > 1 else np.zeros(1)
        scale = 1.0 / np.sqrt(self.unison)
        for start, gate, segments in self._chains(notes, bpm, n):
            length = min(gate + _tail(self.amp_env[3]), n - start)
            if length <= 0:
                continue
            freq, vel = self._trajectory(segments, length)
            # phases depend only on the seed and the chain, so a note sounds the same in any context
            rng = np.random.default_rng([self.seed, start, round(segments[0][1] * 100)])
            sig = np.zeros(length, np.float32)
            for shape in self.osc_shapes:
                for c in cents:
                    sig += scale * osc(shape, freq * 2.0 ** (c / 1200.0), length, rng.random())
            sig /= len(self.osc_shapes)
            gate_n = min(gate, length)
            fenv = adsr(length, *self.filt_env, gate_n).astype(np.float64)
            cut = self.cutoff * 2.0 ** (_ENV_OCTAVES * self.env_amount * fenv)
            if cutoff_c is not None:
                cut = cut * _cutoff_multiplier(cutoff_c[start : start + length])
            amp = adsr(length, *self.amp_env, gate_n) * vel.astype(np.float32)
            if gain_c is not None:
                amp = amp * _gain_linear(gain_c[start : start + length]).astype(np.float32)
            out[start : start + length] += svf(sig, cut, self.q, "lp") * amp
        return out


# --------------------------------------------------------------------------
# FM
# --------------------------------------------------------------------------


@njit(cache=True)
def _fm_loop(f0, ratios, index, algo, feedback, sr):
    """Phase-modulation operators; algo 0 = stack, 1 = pair.

    ``index[k, i]`` is the modulation index operator k receives from operator
    k - 1 at sample i. Carriers are summed and divided by their count.
    """
    nops = ratios.shape[0]
    n = index.shape[1]
    out = np.empty(n, np.float32)
    phase = np.zeros(nops)
    ncar = 1 if algo == 0 else (nops + 1) // 2
    h1 = 0.0
    h2 = 0.0
    for i in range(n):
        prev = 0.0
        total = 0.0
        for k in range(nops):
            if k == 0:
                mod = feedback * 0.5 * (h1 + h2)
            elif algo == 0 or k % 2 == 1:
                mod = index[k, i] * prev
            else:
                mod = 0.0
            y = np.sin(2.0 * np.pi * phase[k] + mod)
            phase[k] += f0 * ratios[k] / sr
            if phase[k] >= 1.0:
                phase[k] -= 1.0
            if k == 0:
                h2 = h1
                h1 = y
            prev = y
            if k == nops - 1 or (algo == 1 and k % 2 == 1):
                total += y
        out[i] = total / ncar
    return out


class FM:
    """Phase-modulation synth: 1-4 sine operators, bell/e-piano/bass tones.

    ``ratios[k]`` is operator k's frequency as a multiple of the note pitch;
    ``indices[k]`` is the modulation index operator k receives from operator
    k - 1 (``indices[0]`` is unused). ``algorithm="stack"`` chains all
    operators in series into the last one (the only carrier); ``"pair"`` forms
    pairs (0 -> 1) and (2 -> 3) whose second members are summed (an odd last
    operator is a carrier on its own). ``index_env`` ADSR scales the indices
    over the note (brightness decays with it) and ``env`` is the amplitude
    ADSR; both are ``(attack_s, decay_s, sustain, release_s)``. ``feedback``
    feeds operator 0 back into itself (adds saw-like richness).

    The ``cutoff`` automation (0-1) scales every modulation index linearly, so
    lower values give a duller tone; ``gain`` is as in the module docstring.
    """

    def __init__(
        self,
        ratios: list[float],
        indices: list[float],
        env: Env,
        index_env: Env,
        feedback: float = 0.0,
        algorithm: Literal["stack", "pair"] = "stack",
    ):
        if not 1 <= len(ratios) <= 4 or len(indices) != len(ratios):
            raise ValueError("FM needs 1-4 operators and one index per ratio")
        if algorithm not in ("stack", "pair"):
            raise ValueError(f"unknown algorithm {algorithm!r}")
        self.ratios = np.asarray(ratios, np.float64)
        self.indices = np.asarray(indices, np.float64)
        self.env = _check_env(env)
        self.index_env = _check_env(index_env)
        self.feedback = float(feedback)
        self.algorithm = algorithm

    def render(
        self, notes: list[Note], bpm: float, n: int, automation: dict[str, np.ndarray] | None = None
    ) -> np.ndarray:
        """Render ``notes`` into ``n`` float32 samples (see the module docstring)."""
        out = np.zeros(n, np.float32)
        cutoff_c = _curve(automation, "cutoff", n)
        gain_c = _curve(automation, "gain", n)
        algo = 0 if self.algorithm == "stack" else 1
        for note in notes:
            start, gate = _span(note, bpm)
            length = min(gate + _tail(self.env[3]), n - start)
            if start >= n or length <= 0:
                continue
            gate_n = min(gate, length)
            ienv = adsr(length, *self.index_env, gate_n).astype(np.float64)
            if cutoff_c is not None:
                ienv = ienv * np.clip(cutoff_c[start : start + length], 0.0, 1.0)
            index = self.indices[:, None] * ienv[None, :]
            sig = _fm_loop(midi_to_hz(note.pitch), self.ratios, index, algo, self.feedback, float(SR))
            amp = adsr(length, *self.env, gate_n) * np.float32(note.vel)
            if gain_c is not None:
                amp = amp * _gain_linear(gain_c[start : start + length]).astype(np.float32)
            out[start : start + length] += sig * amp
        return out


# --------------------------------------------------------------------------
# Karplus-Strong
# --------------------------------------------------------------------------


@njit(cache=True)
def _ks_loop(excitation, eta, lp, gain, length):
    """Plucked-string loop: ring buffer -> allpass (tuning) -> one-pole LP -> gain."""
    size = excitation.shape[0]
    buf = excitation.copy()
    out = np.empty(length, np.float32)
    idx = 0
    ax = 0.0
    ay = 0.0
    ly = 0.0
    for i in range(length):
        x = buf[idx]
        out[i] = x
        ya = eta * x + ax - eta * ay
        ax = x
        ay = ya
        ly = lp * ya + (1.0 - lp) * ly
        buf[idx] = gain * ly
        idx += 1
        if idx == size:
            idx = 0
    return out


def _loop_tuning(f0: float, lp: float) -> tuple[int, float]:
    """Ring-buffer length and allpass coefficient that tune the loop to ``f0`` exactly.

    The loop delay is buffer + allpass + one-pole-LP phase delay, all evaluated
    at ``f0``. The allpass is kept at 1-2 samples (|eta| < 1/3) for stability.
    """
    w0 = 2.0 * np.pi * f0 / SR
    period = SR / f0
    lp_delay = np.angle(1.0 - (1.0 - lp) * np.exp(-1j * w0)) / w0
    size = max(int(period - lp_delay - 1.0), 2)
    ap_delay = period - lp_delay - size
    ratio = np.tan(w0 * ap_delay / 2.0) / np.tan(w0 / 2.0)
    return size, float((1.0 - ratio) / (1.0 + ratio))


class KarplusStrong:
    """Plucked string / guitar / harp-like voice from a recirculating delay line.

    ``brightness`` (0-1) sets how bright the pluck sounds and how long its
    harmonics survive: it controls both the spectrum of the initial noise burst
    and the cutoff of the one-pole low-pass in the loop (higher = brighter,
    longer-lived highs). ``decay`` (< 1) is the per-period feedback gain: closer
    to 1 means a longer ring (0.996 is a few seconds). ``pick_position`` (0-1)
    is where the string is plucked: the excitation is combed with
    ``|sin(pi * k * pick_position)|`` so 0.5 is hollow and mellow, small values
    thin and nasal. The loop is tuned to the note by an allpass fractional
    delay, within a cent or two. Notes are damped with a 0.15 s release after
    their gate.

    The ``cutoff`` automation scales ``brightness`` at each note's onset;
    ``gain`` is as in the module docstring.
    """

    release_s = 0.15
    _loop_cutoff_ref_hz = 110.0

    def __init__(self, brightness: float, decay: float, pick_position: float, seed: int = 1):
        if not 0.0 <= brightness <= 1.0 or not 0.0 < decay < 1.0 or not 0.0 < pick_position < 1.0:
            raise ValueError("brightness in [0, 1], decay in (0, 1), pick_position in (0, 1)")
        self.brightness = float(brightness)
        self.decay = float(decay)
        self.pick_position = float(pick_position)
        self.seed = seed

    def _excitation(self, size: int, f0: float, brightness: float, rng: np.random.Generator) -> np.ndarray:
        """One period of noise with a fixed magnitude shape (comb x tilt) and random phase.

        Working in the frequency domain, where bin k is harmonic k of the
        buffer, keeps the harmonic balance deterministic: the burst is
        noise-like in time but the fundamental always leads the spectrum.
        """
        spec = np.fft.rfft(rng.standard_normal(size))
        k = np.arange(spec.size)
        fc = 300.0 + 5000.0 * brightness**2
        shape = np.abs(np.sin(np.pi * k * self.pick_position)) / (1.0 + (k * f0 / fc) ** 2)
        shape[0] = 0.0
        exc = np.fft.irfft(shape * spec / np.maximum(np.abs(spec), 1e-12), size)
        return exc / max(np.abs(exc).max(), 1e-12)

    def render(
        self, notes: list[Note], bpm: float, n: int, automation: dict[str, np.ndarray] | None = None
    ) -> np.ndarray:
        """Render ``notes`` into ``n`` float32 samples (see the module docstring)."""
        out = np.zeros(n, np.float32)
        cutoff_c = _curve(automation, "cutoff", n)
        gain_c = _curve(automation, "gain", n)
        rng = np.random.default_rng(self.seed)
        for note in notes:
            start, gate = _span(note, bpm)
            length = min(gate + _tail(self.release_s), n - start)
            if start >= n or length <= 0:
                continue
            f0 = midi_to_hz(note.pitch)
            brightness = self.brightness * (float(np.clip(cutoff_c[start], 0.0, 1.0)) if cutoff_c is not None else 1.0)
            # loop low-pass corner: m harmonics above the fundamental, growing with
            # sqrt(pitch) so every note loses its highs at the same rate per second
            m = (1.5 + 6.0 * brightness) * np.sqrt(f0 / self._loop_cutoff_ref_hz)
            lp = float(1.0 - np.exp(-2.0 * np.pi * min(m * f0, 0.45 * SR) / SR))
            size, eta = _loop_tuning(f0, lp)
            sig = _ks_loop(self._excitation(size, f0, brightness, rng), eta, lp, self.decay, length)
            amp = adsr(length, 0.0, 0.0, 1.0, self.release_s, min(gate, length)) * np.float32(note.vel)
            if gain_c is not None:
                amp = amp * _gain_linear(gain_c[start : start + length]).astype(np.float32)
            out[start : start + length] += sig * amp
        return out
