"""Hummed-melody input: pitch-track a recording and turn it into a motif and a key."""

import warnings
from pathlib import Path

import numpy as np
import soundfile as sf

from app.composer.brief import BriefPart
from app.tools import AudioLoadError, _open_audio, key_from_chroma

ANALYSIS_SR = 22050
MAX_SECONDS = 20
HOP = 512
MIN_NOTE_S = 0.08
STABLE_CENTS = 50.0
MIN_NOTES = 3
DEFAULT_BPM = 100.0
FMIN_HZ, FMAX_HZ = 65.0, 1000.0


def _load(path: Path) -> np.ndarray:
    """First 20 s of the file as mono float32 at 22050 Hz (webm/ogg/m4a go through ffmpeg)."""
    import librosa  # pylint: disable=import-outside-toplevel  # heavy: load on first use

    try:
        with _open_audio(str(path)) as audio:
            raw = audio.read(int(MAX_SECONDS * audio.samplerate), dtype="float32", always_2d=True)
            sr = audio.samplerate
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise AudioLoadError(f"Could not decode audio: {exc}") from exc
    mono = raw.mean(axis=1)
    if sr != ANALYSIS_SR and mono.size:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=ANALYSIS_SR)
    return mono.astype(np.float32)


def _runs(midi: np.ndarray) -> list[tuple[int, int, int]]:
    """(first frame, frame count, rounded median MIDI) of every stable voiced run."""
    min_frames = int(np.ceil(MIN_NOTE_S * ANALYSIS_SR / HOP))
    runs, start = [], None
    for i in range(len(midi) + 1):
        voiced = i < len(midi) and not np.isnan(midi[i])
        if start is not None and voiced:
            median = np.median(midi[start:i])
            if abs(midi[i] - median) * 100.0 > STABLE_CENTS:
                runs.append((start, i))
                start = i
        elif start is not None:
            runs.append((start, i))
            start = None
        elif voiced:
            start = i
    return [(a, b - a, int(round(float(np.median(midi[a:b]))))) for a, b in runs
            if b - a >= min_frames]


def melody_part(path: Path, bpm_hint: float | None) -> BriefPart | None:
    """Turn a hummed recording into a motif and a key, or None if no clear tune is found.

    Pitch comes from `librosa.pyin` (65-1000 Hz) over the first 20 s at 22050 Hz. Voiced
    runs of at least 80 ms whose pitch stays within 50 cents of the run median become
    notes; start and duration are quantised to 16ths at `bpm_hint` (default 100). The key
    comes from a duration-weighted pitch-class profile and the Krumhansl profiles.
    Fewer than 3 notes gives None; undecodable audio raises AudioLoadError.
    """
    import librosa  # pylint: disable=import-outside-toplevel

    y = _load(path)
    if y.size < ANALYSIS_SR // 4 or not np.any(y):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f0, _, _ = librosa.pyin(y, fmin=FMIN_HZ, fmax=FMAX_HZ, sr=ANALYSIS_SR,
                                hop_length=HOP, frame_length=2048)
    midi = np.where(np.isnan(f0), np.nan, librosa.hz_to_midi(np.where(np.isnan(f0), 1.0, f0)))
    runs = _runs(midi)
    if len(runs) < MIN_NOTES:
        return None

    sixteenth_s = 60.0 / (bpm_hint or DEFAULT_BPM) / 4.0
    frame_s = HOP / ANALYSIS_SR
    motif, chroma = [], np.zeros(12)
    for first, count, pitch in runs:
        start = round(first * frame_s / sixteenth_s) / 4.0
        dur = max(1, round(count * frame_s / sixteenth_s)) / 4.0
        motif.append((start, dur, pitch))
        chroma[pitch % 12] += dur
    name, mode, _ = key_from_chroma(chroma)
    return BriefPart({"motif": motif, "key": f"{name} {mode}"}, "melody")
