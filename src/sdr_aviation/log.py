"""Write each captured transmission to a WAV file and append a JSONL log line."""
from __future__ import annotations

import json
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import ROOT
from .squelch import Segment


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


def save_segment(seg: Segment, storage: dict, root: Path = ROOT) -> dict:
    """Persist a segment; return the log entry (also appended to data/log/YYYY-MM-DD.jsonl)."""
    day = seg.start.strftime("%Y-%m-%d")
    stamp = seg.start.strftime("%H%M%S")
    rel = Path(storage["audio_dir"]) / day / f"{stamp}.wav"
    write_wav(root / rel, seg.audio, seg.sample_rate)
    entry = {
        "id": f"{day}T{stamp}Z",
        "ts_utc": seg.start.isoformat(timespec="seconds"),
        "ts_local": seg.start.astimezone().isoformat(timespec="seconds"),
        "duration_s": round(seg.duration_s, 2),
        "peak_db": round(seg.peak_db, 1),
        "avg_db": round(seg.avg_db, 1),
        "floor_db": round(seg.floor_db, 1),
        "audio": str(rel),
    }
    log = root / storage["log_dir"] / f"{day}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry
