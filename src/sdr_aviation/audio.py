"""Audio helpers: WAV files, cutting a clip into single calls, noise reduction."""

from __future__ import annotations

import io
import tempfile
import wave
from pathlib import Path
from typing import NamedTuple

import numpy as np


class Call(NamedTuple):
    """One call cut out of a clip by split_calls."""

    audio: np.ndarray
    speech_s: float  # seconds of speech above the noise in it
    start_s: float  # where it starts in the clip


def rms_db(samples: np.ndarray, floor: float = 1e-9) -> float:
    """RMS level in dB relative to full scale (1.0)."""
    return 20 * float(np.log10(max(float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))), floor)))


def read_wav(path) -> tuple[np.ndarray, int]:
    """(samples in -1..1 as float32, sample rate) of a 16-bit mono WAV."""
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError(f"{path}: expected 16-bit mono WAV")
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768, w.getframerate()


def _write(target, samples: np.ndarray, sr: int) -> None:
    with wave.open(target, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


def write_wav(path: Path, samples: np.ndarray, sr: int) -> None:
    """Write samples (-1..1) as a 16-bit mono WAV file (creating its folder)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(str(path), samples, sr)


def to_wav_bytes(samples: np.ndarray, sr: int) -> io.BytesIO:
    """The same WAV in memory, named so the OpenAI client accepts it as a file."""
    b = io.BytesIO()
    _write(b, samples, sr)
    b.seek(0)
    b.name = "a.wav"
    return b


def split_calls(
    samples: np.ndarray,
    sr: int,
    gap_s: float = 0.6,
    margin_db: float = 6.0,
    min_speech_s: float = 0.15,
    win_s: float = 0.05,
) -> list[Call]:
    """Cut a clip into single calls, in time order.

    The squelch can stay open through pauses and join several transmissions into one clip (tower, pilot, readback), and
    the speech model then transcribes only one of them. Cuts go in the middle of each pause of at least gap_s, so every
    sample belongs to exactly one piece: nothing is trimmed, and a very short call (a one-word readback) is kept. Only
    pieces with no speech above the noise (min_speech_s) are skipped,
    as a noise-only piece makes the model hallucinate."""
    n = int(sr * win_s)
    if len(samples) < n * 4:
        return [Call(samples, len(samples) / sr, 0.0)]
    blocks = samples[: len(samples) // n * n].reshape(-1, n)
    db = 20 * np.log10(np.sqrt((blocks**2).mean(1)) + 1e-9)
    voiced = db >= np.percentile(db, 15) + margin_db
    need = max(1, round(gap_s / win_s))
    idx = np.flatnonzero(voiced)
    cuts = []  # block index in the middle of every long pause between speech
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a - 1 >= need:
            cuts.append((a + 1 + b) // 2)
    bounds = [0, *cuts, len(voiced)]
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        speech = float(voiced[a:b].sum()) * win_s
        if speech >= min_speech_s:
            start = 0 if a == 0 else a * n
            end = len(samples) if b == len(voiced) else b * n  # the last piece keeps the remainder after the last block
            out.append(Call(samples[start:end], speech, start / sr))
    return out or [Call(samples, float(voiced.sum()) * win_s, 0.0)]


def write_tmp(samples: np.ndarray, sr: int) -> Path:
    """Write audio to a temporary WAV file (the caller deletes it)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(to_wav_bytes(samples, sr).getvalue())
    return Path(f.name)


def denoise(samples: np.ndarray, sr: int, strength: float = 1.6, floor: float = 0.12) -> np.ndarray:
    """Stationary noise reduction by spectral gating: the noise profile is the quietest frames of the recording."""
    from scipy import signal

    n = 512
    _, _, spec = signal.stft(samples, sr, nperseg=n, noverlap=n * 3 // 4)
    mag = np.abs(spec)
    noise = np.percentile(mag, 15, axis=1, keepdims=True)
    gain = np.clip((mag - strength * noise) / (mag + 1e-9), floor, 1.0)
    gain = signal.convolve2d(gain, np.ones((3, 3)) / 9, mode="same", boundary="symm")  # smooth: less musical noise
    _, y = signal.istft(spec * gain, sr, nperseg=n, noverlap=n * 3 // 4)
    return y[: len(samples)].astype(np.float32)
