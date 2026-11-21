"""Instrument presets: every sound the composer uses, built from our own DSP.

``PRESETS[name](quality)`` returns an ``Instrument``; Subtractive presets cap their
unison at ``quality.unison_voices``. ``PRESET_META`` tells the renderer what each
preset wants (role, extra saturation, sidechain ducking to the kick).
"""

from collections.abc import Callable
from dataclasses import dataclass

from app.dsp.drums import DrumKit, Texture, bass808, clap, hat, kick, snare
from app.dsp.preset_names import PRESET_NAMES
from app.dsp.synths import FM, Instrument, KarplusStrong, Subtractive
from app.render.quality import Quality


@dataclass(frozen=True)
class PresetMeta:
    """What the renderer needs to know about a preset beyond its sound."""

    role_hint: str
    saturation_db: float = 0.0  # > 0: the preset wants warmth/grit (drive in dB)
    duck: bool = False  # True: sidechained to the kick


_VARIANTS = 4  # noise variants per drum piece (see DrumKit)


def _subtractive(quality: Quality, unison: int, **patch) -> Subtractive:
    """Subtractive voice with its unison capped by the quality profile."""
    return Subtractive(unison=min(unison, quality.unison_voices), **patch)


def _drum(name: str, piece, **params) -> DrumKit:
    """Drum preset whose noise is seeded by the preset's own index (no shared noise between pieces)."""
    return DrumKit(piece, params, seed=PRESET_NAMES.index(name) + 1, variants=_VARIANTS)


# --- bass: sub is round and clean, reese is thick and growling, pluck is short, 808 is long ---
def _sub_bass(quality: Quality) -> Instrument:
    """Round, clean low sine/triangle."""
    return _subtractive(
        quality, 1, osc_shapes=["sine", "triangle"], detune_cents=0, cutoff=500, env_amount=0.0, q=0.7,
        amp_env=(0.005, 0.1, 0.9, 0.12), filt_env=(0, 0, 0, 0))


def _reese_bass(quality: Quality) -> Instrument:
    """Thick, growling detuned saws."""
    return _subtractive(
        quality, 3, osc_shapes=["saw", "saw"], detune_cents=18, cutoff=900, env_amount=0.3, q=1.2,
        amp_env=(0.01, 0.2, 0.85, 0.2), filt_env=(0.05, 0.4, 0.4, 0.2))


def _pluck_bass(quality: Quality) -> Instrument:
    """Short, punchy filtered pluck."""
    return _subtractive(
        quality, 1, osc_shapes=["saw", "square"], detune_cents=0, cutoff=450, env_amount=0.9, q=2.0,
        amp_env=(0.003, 0.18, 0.35, 0.1), filt_env=(0.001, 0.15, 0.0, 0.1))


def _bass_808(_quality: Quality) -> Instrument:
    """Long, round decaying sine with a gentle growl; released at note end."""
    return DrumKit(bass808, dict(decay_ms=900, drive=2.5), pitched=True)


# --- pads: lush detuned saws, slow attack; glass is bright, airy and shimmering ---
def _warm_pad(quality: Quality) -> Instrument:
    """Lush, warm detuned saws with a slow attack."""
    return _subtractive(
        quality, 5, osc_shapes=["saw", "triangle"], detune_cents=14, cutoff=1400, env_amount=0.2, q=0.8,
        amp_env=(0.6, 0.5, 0.8, 1.2), filt_env=(0.8, 1.0, 0.5, 1.0))


def _glass_pad(quality: Quality) -> Instrument:
    """Bright, airy, shimmering pad."""
    return _subtractive(
        quality, 4, osc_shapes=["square", "sine"], detune_cents=8, cutoff=3500, env_amount=0.2, q=0.9,
        amp_env=(0.5, 0.5, 0.8, 1.5), filt_env=(0.6, 1.0, 0.6, 1.0))


# --- leads: present and cutting, a touch of glide ---
def _saw_lead(quality: Quality) -> Instrument:
    """Present, cutting detuned saw lead."""
    return _subtractive(
        quality, 3, osc_shapes=["saw", "saw"], detune_cents=10, cutoff=3500, env_amount=0.5, q=1.0,
        amp_env=(0.01, 0.1, 0.8, 0.15), filt_env=(0.005, 0.2, 0.5, 0.2), glide=0.04)


def _square_lead(quality: Quality) -> Instrument:
    """Hollow, reedy square lead (a single voice: stacked squares peak above 1.3)."""
    return _subtractive(
        quality, 1, osc_shapes=["square"], detune_cents=0, cutoff=1800, env_amount=0.4, q=0.8,
        amp_env=(0.01, 0.1, 0.8, 0.15), filt_env=(0.005, 0.15, 0.5, 0.15), glide=0.03)


# --- keys and plucks ---
def _fm_epiano(_quality: Quality) -> Instrument:
    """Rhodes-like: 1:1 body with a short bright index burst and a faint 14:1 tine."""
    return FM([14.0, 1.0, 1.0], [0.0, 0.4, 2.5], env=(0.003, 1.2, 0.25, 0.35), index_env=(0.001, 0.25, 0.15, 0.3))


def _fm_bell(_quality: Quality) -> Instrument:
    """Glassy inharmonic bell (1:3.5) that rings and dims."""
    return FM([3.5, 1.0], [0.0, 3.5], env=(0.001, 2.0, 0.1, 1.5), index_env=(0.001, 1.5, 0.1, 1.0))


def _ks_guitar(_quality: Quality) -> Instrument:
    """Warm nylon-ish plucked string."""
    return KarplusStrong(0.55, 0.996, 0.3)


def _ks_pluck(_quality: Quality) -> Instrument:
    """Bright, short harp-like pluck."""
    return KarplusStrong(0.8, 0.992, 0.15)


# --- drums ---
def _kick_house(_quality: Quality) -> Instrument:
    """Punchy kick, 50-60 Hz body, short click."""
    return _drum("kick_house", kick, pitch_start=150, pitch_end=52, sweep_ms=35, decay_ms=320, click=0.25)


def _kick_lofi(_quality: Quality) -> Instrument:
    """Soft, rounded kick."""
    return _drum("kick_lofi", kick, pitch_start=110, pitch_end=48, sweep_ms=60, decay_ms=380, click=0.04)


def _kick_808(_quality: Quality) -> Instrument:
    """Long sub boom."""
    return _drum("kick_808", kick, pitch_start=90, pitch_end=42, sweep_ms=80, decay_ms=900, click=0.08)


def _kick_dnb(_quality: Quality) -> Instrument:
    """Tight, snappy kick."""
    return _drum("kick_dnb", kick, pitch_start=200, pitch_end=60, sweep_ms=20, decay_ms=180, click=0.3)


def _snare_tight(_quality: Quality) -> Instrument:
    """Crisp snare, balanced tone and rattle."""
    return _drum("snare_tight", snare, tone_hz=190, tone_decay_ms=90, noise_decay_ms=130, noise_hp=1500)


def _snare_lofi(_quality: Quality) -> Instrument:
    """Dusty, loose, low snare."""
    return _drum("snare_lofi", snare, tone_hz=170, tone_decay_ms=110, noise_decay_ms=220, noise_hp=800)


def _snare_dnb(_quality: Quality) -> Instrument:
    """Sharp cracking snare."""
    return _drum("snare_dnb", snare, tone_hz=220, tone_decay_ms=70, noise_decay_ms=150, noise_hp=2000)


def _clap(_quality: Quality) -> Instrument:
    """Four-burst hand clap."""
    return _drum("clap", clap, spread_ms=9, decay_ms=180)


def _hat_closed(_quality: Quality) -> Instrument:
    """Bright metallic tick."""
    return _drum("hat_closed", hat, open_=False, decay_ms=45, metallic=True)


def _hat_open(_quality: Quality) -> Instrument:
    """Bright metallic sizzle that rings."""
    return _drum("hat_open", hat, open_=True, decay_ms=320, metallic=True)


# --- textures: sound for each note's duration, pitch ignored ---
def _vinyl_crackle(_quality: Quality) -> Instrument:
    """Sparse pops over a soft hiss."""
    return Texture("vinyl_crackle")


def _tape_hiss(_quality: Quality) -> Instrument:
    """Soft hiss with a slow wobble."""
    return Texture("tape_hiss")


def _riser(_quality: Quality) -> Instrument:
    """Noise sweeping up from ~200 Hz to ~8 kHz, building tension."""
    return Texture("riser")


PRESETS: dict[str, Callable[[Quality], Instrument]] = {
    "sub_bass": _sub_bass, "reese_bass": _reese_bass, "pluck_bass": _pluck_bass, "bass_808": _bass_808,
    "warm_pad": _warm_pad, "glass_pad": _glass_pad, "saw_lead": _saw_lead, "square_lead": _square_lead,
    "fm_epiano": _fm_epiano, "fm_bell": _fm_bell, "ks_guitar": _ks_guitar, "ks_pluck": _ks_pluck,
    "kick_house": _kick_house, "kick_lofi": _kick_lofi, "kick_808": _kick_808, "kick_dnb": _kick_dnb,
    "snare_tight": _snare_tight, "snare_lofi": _snare_lofi, "snare_dnb": _snare_dnb, "clap": _clap,
    "hat_closed": _hat_closed, "hat_open": _hat_open,
    "vinyl_crackle": _vinyl_crackle, "tape_hiss": _tape_hiss, "riser": _riser,
}

PRESET_META: dict[str, PresetMeta] = {
    "sub_bass": PresetMeta("bass", duck=True),
    "reese_bass": PresetMeta("bass", saturation_db=3.0, duck=True),
    "pluck_bass": PresetMeta("bass", saturation_db=1.0, duck=True),
    "bass_808": PresetMeta("bass", saturation_db=4.0, duck=True),
    "warm_pad": PresetMeta("pad", duck=True),
    "glass_pad": PresetMeta("pad", duck=True),
    "saw_lead": PresetMeta("lead", saturation_db=1.0),
    "square_lead": PresetMeta("lead", saturation_db=1.0),
    "fm_epiano": PresetMeta("keys", saturation_db=2.0),
    "fm_bell": PresetMeta("keys"),
    "ks_guitar": PresetMeta("pluck", saturation_db=1.0),
    "ks_pluck": PresetMeta("pluck"),
    "kick_house": PresetMeta("kick"),
    "kick_lofi": PresetMeta("kick", saturation_db=3.0),
    "kick_808": PresetMeta("kick", saturation_db=1.0),
    "kick_dnb": PresetMeta("kick"),
    "snare_tight": PresetMeta("snare"),
    "snare_lofi": PresetMeta("snare", saturation_db=3.0),
    "snare_dnb": PresetMeta("snare"),
    "clap": PresetMeta("clap"),
    "hat_closed": PresetMeta("hat_closed"),
    "hat_open": PresetMeta("hat_open"),
    "vinyl_crackle": PresetMeta("texture"),
    "tape_hiss": PresetMeta("texture"),
    "riser": PresetMeta("texture"),
}

__all__ = ["PRESET_META", "PRESET_NAMES", "PRESETS", "PresetMeta"]
