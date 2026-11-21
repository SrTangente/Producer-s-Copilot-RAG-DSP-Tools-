"""Render quality profiles: how much CPU the renderer may spend on a track.

``full`` is the default; ``lite`` is the fallback when a render would not fit
the time budget (set ``RENDER_QUALITY=lite``) so quality drops before duration.
"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Quality:
    """Limits the synth, reverb and limiter stages take from the active profile."""

    name: str
    unison_voices: int
    reverb_lines: int
    reverb_max_s: float
    limiter_oversample: int


QUALITY: dict[str, Quality] = {
    "full": Quality("full", unison_voices=5, reverb_lines=8, reverb_max_s=2.5, limiter_oversample=4),
    "lite": Quality("lite", unison_voices=3, reverb_lines=4, reverb_max_s=1.2, limiter_oversample=2),
}


def current_quality() -> Quality:
    """Profile named by the ``RENDER_QUALITY`` env var (default ``full``)."""
    name = os.environ.get("RENDER_QUALITY", "full")
    if name not in QUALITY:
        raise ValueError(f"unknown RENDER_QUALITY {name!r}; valid values: {', '.join(QUALITY)}")
    return QUALITY[name]
