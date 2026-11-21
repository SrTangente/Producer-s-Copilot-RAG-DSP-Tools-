"""Genre templates: tempo, harmony, form, instrumentation and drum grooves."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TrackSpec:
    """One instrument track: id (role name for single-instance roles), role, preset."""

    id: str
    role: str
    preset: str
    pan: float = 0.0
    gain_db: float = 0.0


@dataclass(frozen=True)
class Genre:
    """Everything the composer needs to know about a genre."""

    id: str
    name: str
    bpm_range: tuple[int, int]
    progressions: list[list[str]]  # valid for mode_bias
    alt_progressions: list[list[str]]  # idiomatic for the other mode
    forms: list[list[tuple[str, int]]]  # (section name, bars)
    default_tracks: list[TrackSpec]
    drum_patterns: dict[str, dict[str, list[int]]]  # section -> role -> 16th steps
    bass_pattern: list[int]  # 16th steps in a bar where the bass plays
    mode_bias: str
    swing: float = 0.0  # 1.0 delays swung notes by a full triplet feel
    swing_unit: int = 16  # 16: swing odd 16ths; 8: also swing the off-beat 8ths
    lufs_target: float = -14.0
    true_peak_ceiling: float = -1.0
    moods: list[str] = field(default_factory=list)

    def progressions_for(self, mode: str) -> list[list[str]]:
        """Progressions that are diatonic in the given mode."""
        return self.progressions if mode == self.mode_bias else self.alt_progressions


_LOFI_BEAT = {"kick": [0, 7, 10], "snare": [4, 12], "hat_closed": [0, 2, 4, 6, 8, 10, 12, 14]}
_HOUSE_BEAT = {"kick": [0, 4, 8, 12], "clap": [4, 12], "hat_closed": [1, 3, 5, 7, 9, 11, 13, 15],
               "hat_open": [2, 6, 10, 14]}
_SYNTH_BEAT = {"kick": [0, 6, 8, 14], "snare": [4, 12], "hat_closed": [0, 2, 4, 6, 8, 10, 12, 14]}
_TRAP_BEAT = {"kick": [0, 7, 10], "snare": [8], "clap": [8],
              "hat_closed": [0, 2, 4, 6, 8, 10, 12, 13, 14, 15], "hat_open": [14]}
_DNB_BEAT = {"kick": [0, 10], "snare": [4, 12], "hat_closed": [0, 2, 4, 6, 8, 10, 12, 14]}


def _sparse(beat: dict[str, list[int]], keep: tuple[str, ...]) -> dict[str, list[int]]:
    return {role: list(steps) for role, steps in beat.items() if role in keep}


GENRES: dict[str, Genre] = {
    "lofi": Genre(
        id="lofi", name="Lo-fi", bpm_range=(70, 90), mode_bias="minor", swing=0.58,
        swing_unit=8,
        progressions=[["VImaj7", "VII7", "i7", "i7"], ["i7", "iv7", "VII7", "IIImaj7"],
                      ["i7", "VImaj7", "iv7", "VII7"], ["i7", "VI", "III", "VII"]],
        alt_progressions=[["ii7", "V7", "Imaj7", "vi7"], ["Imaj7", "vi7", "ii7", "V7"],
                          ["Imaj7", "IVmaj7", "iii7", "vi7"]],
        forms=[[("intro", 4), ("a", 8), ("b", 8), ("a", 8), ("outro", 4)],
               [("intro", 4), ("a", 8), ("b", 8), ("a", 8), ("b", 8), ("outro", 4)]],
        default_tracks=[
            TrackSpec("kick", "kick", "kick_lofi"), TrackSpec("snare", "snare", "snare_lofi"),
            TrackSpec("hat_closed", "hat_closed", "hat_closed", pan=0.2, gain_db=-6.0),
            TrackSpec("bass", "bass", "sub_bass"),
            TrackSpec("keys", "keys", "fm_epiano", pan=-0.2),
            TrackSpec("texture", "texture", "vinyl_crackle", gain_db=-12.0)],
        drum_patterns={"default": _LOFI_BEAT, "intro": _sparse(_LOFI_BEAT, ("hat_closed",)),
                       "outro": _sparse(_LOFI_BEAT, ("kick", "hat_closed"))},
        bass_pattern=[0, 7, 10], moods=["mellow", "nostalgic", "cozy", "rainy"]),
    "house": Genre(
        id="house", name="House", bpm_range=(120, 126), mode_bias="minor", swing=0.3,
        progressions=[["i", "VI", "III", "VII"], ["i7", "iv7", "i7", "v"],
                      ["VI", "VII", "i", "i"], ["i", "III", "VII", "iv"]],
        alt_progressions=[["I", "V", "vi", "IV"], ["vi", "IV", "I", "V"], ["I", "iii", "IV", "V"]],
        forms=[[("intro", 16), ("build", 8), ("drop", 16), ("break", 8), ("drop", 16),
                ("outro", 8)],
               [("intro", 8), ("build", 8), ("drop", 16), ("break", 8), ("drop", 16),
                ("outro", 8)]],
        default_tracks=[
            TrackSpec("kick", "kick", "kick_house"), TrackSpec("clap", "clap", "clap"),
            TrackSpec("hat_closed", "hat_closed", "hat_closed", pan=0.15, gain_db=-6.0),
            TrackSpec("hat_open", "hat_open", "hat_open", pan=-0.15, gain_db=-8.0),
            TrackSpec("bass", "bass", "pluck_bass"),
            TrackSpec("pad", "pad", "warm_pad", gain_db=-4.0),
            TrackSpec("lead", "lead", "saw_lead", pan=0.1, gain_db=-3.0)],
        drum_patterns={"default": _HOUSE_BEAT,
                       "intro": _sparse(_HOUSE_BEAT, ("kick", "hat_closed")),
                       "build": _sparse(_HOUSE_BEAT, ("kick", "clap", "hat_closed")),
                       "break": {"hat_closed": [2, 6, 10, 14]},
                       "outro": _sparse(_HOUSE_BEAT, ("kick", "hat_closed"))},
        bass_pattern=[2, 6, 10, 14], moods=["driving", "euphoric", "hypnotic", "sunny"]),
    "synthwave": Genre(
        id="synthwave", name="Synthwave", bpm_range=(85, 110), mode_bias="minor", swing=0.0,
        progressions=[["i", "VI", "III", "VII"], ["i", "VII", "VI", "VII"],
                      ["VI", "VII", "i", "i"], ["i", "iv", "VI", "V"]],
        alt_progressions=[["I", "V", "vi", "IV"], ["vi", "IV", "I", "V"], ["I", "IV", "V", "IV"]],
        forms=[[("intro", 8), ("verse", 8), ("chorus", 8), ("verse", 8), ("chorus", 8),
                ("outro", 8)],
               [("intro", 4), ("verse", 8), ("chorus", 8), ("bridge", 4), ("chorus", 8),
                ("outro", 4)]],
        default_tracks=[
            TrackSpec("kick", "kick", "kick_house"), TrackSpec("snare", "snare", "snare_tight"),
            TrackSpec("hat_closed", "hat_closed", "hat_closed", pan=0.2, gain_db=-7.0),
            TrackSpec("bass", "bass", "pluck_bass"),
            TrackSpec("pad", "pad", "warm_pad", gain_db=-4.0),
            TrackSpec("lead", "lead", "saw_lead", pan=0.1, gain_db=-3.0)],
        drum_patterns={"default": _SYNTH_BEAT, "intro": _sparse(_SYNTH_BEAT, ("hat_closed",)),
                       "bridge": _sparse(_SYNTH_BEAT, ("kick", "snare")),
                       "outro": _sparse(_SYNTH_BEAT, ("kick", "hat_closed"))},
        bass_pattern=[0, 2, 4, 6, 8, 10, 12, 14], moods=["neon", "nostalgic", "driving", "dreamy"]),
    "ambient": Genre(
        id="ambient", name="Ambient", bpm_range=(60, 90), mode_bias="major", swing=0.0,
        lufs_target=-16.0,
        progressions=[["Imaj7", "IV", "vi7", "Vsus4"], ["I", "iii", "IV", "I"],
                      ["vi", "IV", "I", "V"], ["Imaj7", "IVmaj7", "Imaj7", "Vsus2"]],
        alt_progressions=[["i", "VI", "III", "VII"], ["i7", "iv7", "VI", "VII"], ["VImaj7", "VII", "i", "i"]],
        forms=[[("intro", 8), ("develop", 16), ("peak", 8), ("outro", 8)],
               [("intro", 8), ("develop", 8), ("peak", 8), ("develop", 8), ("outro", 8)]],
        default_tracks=[
            TrackSpec("pad", "pad", "glass_pad"),
            TrackSpec("keys", "keys", "fm_bell", pan=0.2, gain_db=-5.0),
            TrackSpec("texture", "texture", "tape_hiss", gain_db=-14.0)],
        drum_patterns={"default": {}},
        bass_pattern=[0], moods=["calm", "floating", "vast", "dreamy"]),
    "trap": Genre(
        id="trap", name="Trap", bpm_range=(130, 150), mode_bias="minor", swing=0.0,
        progressions=[["i", "VI", "III", "VII"], ["i", "i", "VI", "v"],
                      ["i", "iv", "i", "VII"], ["VI", "VII", "i", "i"]],
        alt_progressions=[["vi", "IV", "I", "V"], ["I", "V", "vi", "iii"], ["vi", "V", "IV", "IV"]],
        forms=[[("intro", 8), ("verse", 16), ("hook", 8), ("verse", 16), ("hook", 8),
                ("outro", 8)],
               [("intro", 4), ("hook", 8), ("verse", 16), ("hook", 8), ("outro", 4)]],
        default_tracks=[
            TrackSpec("kick", "kick", "kick_808"), TrackSpec("snare", "snare", "snare_tight"),
            TrackSpec("clap", "clap", "clap", gain_db=-3.0),
            TrackSpec("hat_closed", "hat_closed", "hat_closed", pan=0.2, gain_db=-7.0),
            TrackSpec("hat_open", "hat_open", "hat_open", pan=-0.2, gain_db=-9.0),
            TrackSpec("bass", "bass", "bass_808"),
            TrackSpec("pad", "pad", "glass_pad", gain_db=-6.0),
            TrackSpec("pluck", "pluck", "ks_pluck", pan=-0.1, gain_db=-4.0)],
        drum_patterns={"default": _TRAP_BEAT,
                       "intro": _sparse(_TRAP_BEAT, ("hat_closed",)),
                       "verse": _sparse(_TRAP_BEAT, ("kick", "snare", "hat_closed")),
                       "outro": _sparse(_TRAP_BEAT, ("kick", "hat_closed"))},
        bass_pattern=[0, 7, 10], moods=["dark", "aggressive", "cold", "menacing"]),
    "dnb": Genre(
        id="dnb", name="Drum and bass", bpm_range=(170, 176), mode_bias="minor", swing=0.0,
        progressions=[["i", "VI", "III", "VII"], ["i", "i", "VII", "VI"],
                      ["i", "iv", "VI", "VII"], ["VI", "VII", "i", "v"]],
        alt_progressions=[["vi", "IV", "I", "V"], ["I", "V", "vi", "IV"], ["IV", "V", "vi", "vi"]],
        forms=[[("intro", 16), ("drop", 32), ("break", 16), ("drop", 32), ("outro", 16)],
               [("intro", 8), ("drop", 16), ("break", 8), ("drop", 16), ("outro", 8)]],
        default_tracks=[
            TrackSpec("kick", "kick", "kick_dnb"), TrackSpec("snare", "snare", "snare_dnb"),
            TrackSpec("hat_closed", "hat_closed", "hat_closed", pan=0.2, gain_db=-7.0),
            TrackSpec("bass", "bass", "reese_bass"),
            TrackSpec("pad", "pad", "glass_pad", gain_db=-6.0)],
        drum_patterns={"default": _DNB_BEAT,
                       "intro": _sparse(_DNB_BEAT, ("hat_closed",)),
                       "break": {"hat_closed": [0, 4, 8, 12]},
                       "outro": _sparse(_DNB_BEAT, ("kick", "hat_closed"))},
        bass_pattern=[0, 3, 6, 10, 12], moods=["intense", "rolling", "dark", "energetic"]),
}
