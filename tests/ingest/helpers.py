"""Synthetic audio for the ingest tests."""

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def sung_melody(midis, note_s=0.5, vibrato_cents=15.0, noise=0.0, sr=22050, seed=0):
    """A hummed melody: harmonic sines with vibrato, one note after another."""
    rng = np.random.default_rng(seed)
    pieces = []
    for midi in midis:
        n = int(note_s * sr)
        t = np.arange(n) / sr
        cents = vibrato_cents * np.sin(2 * np.pi * 5.5 * t)
        freq = 440.0 * 2.0 ** ((midi - 69 + cents / 100.0) / 12)
        phase = 2 * np.pi * np.cumsum(freq) / sr
        tone = np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)
        fade = min(int(0.01 * sr), n // 2)
        env = np.ones(n)
        env[:fade] = np.linspace(0, 1, fade)
        env[-fade:] = np.linspace(1, 0, fade)
        pieces.append(tone * env)
    y = 0.4 * np.concatenate(pieces) / 1.75
    y = y + noise * rng.standard_normal(len(y))
    return y.astype(np.float32)


def encode_with_ffmpeg(y, path, sr=22050):
    """Encode a mono signal with ffmpeg; the codec follows the extension (webm = opus)."""
    path = Path(path)
    wav = path.with_suffix(".src.wav")
    sf.write(wav, y, sr)
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(wav),
                    str(path)], check=True)
    return path
