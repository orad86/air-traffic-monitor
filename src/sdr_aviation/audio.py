"""Audio helpers: cut a recording at the pauses between calls."""
from __future__ import annotations

import io
import wave

import numpy as np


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


def split_on_pauses(x: np.ndarray, sr: int, gap_s: float = 0.5, margin_db: float = 6.0,
                    min_s: float = 0.5, pad_s: float = 0.2, win_s: float = 0.05) -> list[np.ndarray]:
    """Pieces of speech separated by pauses of at least gap_s (louder than the noise floor by margin_db).

    Long recordings often hold a pilot call, the tower's reply and a readback; models tend to transcribe only
    the first part of such audio, so each piece is transcribed on its own."""
    n = int(sr * win_s)
    if len(x) < n * 2:
        return [x]
    blocks = x[: len(x) // n * n].reshape(-1, n)
    db = 20 * np.log10(np.sqrt((blocks ** 2).mean(1)) + 1e-9)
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
    out = [x[max(0, a * n - pad): min(len(x), b * n + pad)] for a, b in pieces if (b - a) * win_s >= min_s]
    return out or [x]
