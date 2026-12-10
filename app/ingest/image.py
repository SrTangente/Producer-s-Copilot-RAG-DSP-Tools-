"""Image input: colour and light of a picture become mood, brightness, mode and energy."""

import colorsys
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.composer.brief import BriefPart

SIZE = (64, 64)
DARK_LUMA = 0.45  # mean luminance below this reads as minor
VERY_DARK_LUMA = 0.2
GREY_SATURATION = 0.12  # below this the hue means nothing

# (upper hue bound in degrees, mood); moods are ones the genres know.
_HUE_MOODS = [(15, "intense"), (45, "driving"), (70, "sunny"), (160, "calm"), (200, "floating"),
              (260, "dreamy"), (300, "neon"), (345, "nostalgic"), (360, "intense")]


def _mean_hue_deg(hsv: np.ndarray) -> float:
    """Circular mean of the hue, weighted by saturation, in degrees."""
    angle = hsv[..., 0] * 2 * np.pi
    weight = hsv[..., 1]
    return float(np.degrees(np.arctan2((np.sin(angle) * weight).sum(),
                                       (np.cos(angle) * weight).sum())) % 360)


def image_part(path: Path) -> BriefPart:
    """Read an image and suggest mood, brightness, key_mode and energy.

    The picture is shrunk to 64x64. The saturation-weighted mean hue picks the mood,
    mean luminance gives `brightness` (dark pictures give a minor `key_mode`), and mean
    saturation gives `energy`. Raises ValueError if the file is not an image.
    """
    try:
        with Image.open(path) as img:
            rgb = np.asarray(img.convert("RGB").resize(SIZE), dtype=float) / 255.0
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as exc:
        raise ValueError("The file is not a readable image.") from exc

    luma = float((0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).mean())
    hsv = np.array([[colorsys.rgb_to_hsv(*px) for px in row] for row in rgb])
    saturation = float(hsv[..., 1].mean())
    hue = _mean_hue_deg(hsv)

    if luma < VERY_DARK_LUMA:
        mood = "dark"
    elif saturation < GREY_SATURATION:
        mood = "mellow" if luma < 0.7 else "calm"
    else:
        mood = next(m for bound, m in _HUE_MOODS if hue < bound)
    return BriefPart({
        "mood": mood,
        "brightness": round(luma, 3),
        "key_mode": "minor" if luma < DARK_LUMA else "major",
        "energy": round(saturation, 3),
    }, "image")
