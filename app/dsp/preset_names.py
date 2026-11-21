"""Names of the instrument presets (a leaf module, so the score schema can use it without importing the DSP)."""

PRESET_NAMES: tuple[str, ...] = (
    "sub_bass", "reese_bass", "pluck_bass", "bass_808",
    "warm_pad", "glass_pad", "saw_lead", "square_lead",
    "fm_epiano", "fm_bell", "ks_guitar", "ks_pluck",
    "kick_house", "kick_lofi", "kick_808", "kick_dnb",
    "snare_tight", "snare_lofi", "snare_dnb", "clap",
    "hat_closed", "hat_open", "vinyl_crackle", "tape_hiss", "riser",
)
