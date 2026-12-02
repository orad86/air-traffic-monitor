"""Audio helpers: cut a recording at the pauses between calls."""

from __future__ import annotations

import io
import shutil
import subprocess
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


def read_wav(path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768, w.getframerate()


def to_wav_bytes(x: np.ndarray, sr: int) -> io.BytesIO:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    b.seek(0)
    b.name = "a.wav"
    return b


def split_on_pauses(
    x: np.ndarray,
    sr: int,
    gap_s: float = 0.5,
    margin_db: float = 6.0,
    min_s: float = 0.5,
    pad_s: float = 0.2,
    win_s: float = 0.05,
) -> list[np.ndarray]:
    """Pieces of speech separated by pauses of at least gap_s (louder than the noise floor by margin_db).

    Long recordings often hold a pilot call, the tower's reply and a readback; models tend to transcribe only
    the first part of such audio, so each piece is transcribed on its own."""
    n = int(sr * win_s)
    if len(x) < n * 2:
        return [x]
    blocks = x[: len(x) // n * n].reshape(-1, n)
    db = 20 * np.log10(np.sqrt((blocks**2).mean(1)) + 1e-9)
    quiet = db < np.percentile(db, 15) + margin_db
    pieces, start, qrun = [], None, 0
    for i, q in enumerate(quiet):
        if not q:
            start = i if start is None else start
            qrun = 0
        elif start is not None:
            qrun += 1
            if qrun * win_s >= gap_s:
                pieces.append((start, i - qrun + 1))
                start, qrun = None, 0
    if start is not None:
        pieces.append((start, len(quiet)))
    pad = int(pad_s * sr)
    out = [x[max(0, a * n - pad) : min(len(x), b * n + pad)] for a, b in pieces if (b - a) * win_s >= min_s]
    return out or [x]


def split_calls(
    x: np.ndarray, sr: int, gap_s: float = 0.6, margin_db: float = 6.0, min_speech_s: float = 0.15, win_s: float = 0.05
) -> list[Call]:
    """Cut a clip into single calls, in time order.

    The squelch can stay open through pauses and join several transmissions into one clip (tower, pilot, readback), and
    the speech model then transcribes only one of them. Cuts go in the middle of each pause of at least gap_s, so every
    sample belongs to exactly one piece: nothing is trimmed, and a very short call (a one-word readback) is kept. Only
    pieces with no speech above the noise (min_speech_s) are skipped, as a noise-only piece makes the model hallucinate."""
    n = int(sr * win_s)
    if len(x) < n * 4:
        return [Call(x, len(x) / sr, 0.0)]
    blocks = x[: len(x) // n * n].reshape(-1, n)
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
            end = len(x) if b == len(voiced) else b * n  # the last piece keeps the remainder after the last block
            out.append(Call(x[start:end], speech, start / sr))
    return out or [Call(x, float(voiced.sum()) * win_s, 0.0)]


def write_tmp(x: np.ndarray, sr: int) -> Path:
    """Write audio to a temporary WAV file (the caller deletes it)."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(to_wav_bytes(x, sr).getvalue())
    return Path(f.name)


def slow(x: np.ndarray, sr: int, factor: float = 1.25) -> np.ndarray:
    """Make the recording `factor` times longer without changing the pitch (rubberband). 1.25 = 80% speed."""
    exe = shutil.which("rubberband")
    if not exe:
        raise RuntimeError("rubberband not found. Install with: brew install rubberband")
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "in.wav", Path(d) / "out.wav"
        src.write_bytes(to_wav_bytes(x, sr).getvalue())
        subprocess.run([exe, "-q", "-t", str(factor), str(src), str(dst)], check=True, capture_output=True)
        y, _ = read_wav(dst)
    return y


def denoise(x: np.ndarray, sr: int, strength: float = 1.6, floor: float = 0.12) -> np.ndarray:
    """Stationary noise reduction by spectral gating: the noise profile is the quietest frames of the recording."""
    from scipy import signal

    n = 512
    _, _, spec = signal.stft(x, sr, nperseg=n, noverlap=n * 3 // 4)
    mag = np.abs(spec)
    noise = np.percentile(mag, 15, axis=1, keepdims=True)
    gain = np.clip((mag - strength * noise) / (mag + 1e-9), floor, 1.0)
    gain = signal.convolve2d(gain, np.ones((3, 3)) / 9, mode="same", boundary="symm")  # smooth: less musical noise
    _, y = signal.istft(spec * gain, sr, nperseg=n, noverlap=n * 3 // 4)
    return y[: len(x)].astype(np.float32)


def apply_steps(x: np.ndarray, sr: int, steps: str) -> np.ndarray:
    """steps like "denoise+slow:1.25" (applied left to right)."""
    for step in steps.split("+"):
        name, _, arg = step.partition(":")
        if name == "denoise":
            x = denoise(x, sr)
        elif name == "slow":
            x = slow(x, sr, float(arg or 1.25))
        elif name == "level":
            x = np.clip(x / (np.percentile(np.abs(x), 99.5) + 1e-9) * 0.7, -1, 1)
        else:
            raise ValueError(f"unknown audio step: {step}")
    return x
