"""Reference-song input: only measured features (tempo, key, tone, loudness), never melody or audio."""

from pathlib import Path

from app.composer.brief import BriefPart
from app.tools import analyze_audio

CENTROID_LO_HZ, CENTROID_HI_HZ = 1000.0, 4000.0


def _unit(value: float) -> float:
    return min(1.0, max(0.0, value))


def reference_part(path: Path) -> BriefPart:
    """Suggest bpm, key, brightness and energy from a reference track's analysis.

    brightness = clamp((spectral centroid - 1000 Hz) / 3000 Hz, 0, 1).
    energy = 0.6 * loudness + 0.4 * density, where loudness = clamp((LUFS-I + 30) / 22)
    (-30 LUFS -> 0, -8 LUFS -> 1) and density = clamp((20 - crest factor dB) / 14)
    (a crest of 20 dB -> 0, 6 dB or less -> 1: squashed, sustained music feels busier).
    Raises AudioLoadError if the file cannot be decoded.
    """
    metrics = analyze_audio(str(path))
    fields: dict = {}
    if metrics["bpm"] > 0:
        fields["bpm"] = round(float(metrics["bpm"]), 1)
    fields["key"] = f"{metrics['key']} {metrics['mode']}"
    centroid = float(metrics["spectral_centroid_mean_hz"])
    fields["brightness"] = round(_unit((centroid - CENTROID_LO_HZ)
                                       / (CENTROID_HI_HZ - CENTROID_LO_HZ)), 3)
    loudness = _unit((float(metrics["lufs_i"]) + 30.0) / 22.0)
    density = _unit((20.0 - float(metrics["crest_factor_db"])) / 14.0)
    fields["energy"] = round(0.6 * loudness + 0.4 * density, 3)
    return BriefPart(fields, "reference")
