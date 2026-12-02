"""Write each captured transmission to a WAV file (and its raw IQ) and append a JSONL log line."""

from __future__ import annotations

import json
import wave
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .config import ROOT, Radio
from .squelch import Segment


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


def audio_stats(audio: np.ndarray) -> dict:
    """Level of the WAV we hand to the transcriber: too quiet or clipped both hurt."""
    a = np.abs(audio.astype(np.float64))
    return {
        "audio_rms_db": round(20 * float(np.log10(max(float(np.sqrt(np.mean(a**2))), 1e-9))), 1),
        "audio_clip_pct": round(100 * float(np.mean(a >= 1.0)), 3),
    }


def iq_meta(r: Radio) -> dict:
    return {
        "format": "cu8",
        "rate": r.iq_rate,
        "target_mhz": r.frequency_mhz,
        "center_hz": round(r.frequency_mhz * 1e6 - r.tune_offset_hz),
        "tune_offset_hz": r.tune_offset_hz,
        "gain": r.gain,
        "ppm": r.ppm,
        "radio": asdict(r),
        "version": __version__,
    }


def save_segment(seg: Segment, storage: dict, root: Path = ROOT, radio: Radio | None = None) -> dict:
    """Persist a segment; return the log entry (also appended to data/log/YYYY-MM-DD.jsonl).

    With raw IQ in the segment (and storage.save_iq, default on) also writes <stamp>.cu8 (interleaved uint8
    I/Q, opens in inspectrum / SDR++) plus <stamp>.cu8.json (tuning, gain, rate, version) and adds IQ quality
    metrics to the entry (see iq.analyze)."""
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
        **audio_stats(seg.audio),
    }
    if seg.raw and radio and storage.get("save_iq", True):
        from .iq import analyze

        iq_rel = rel.with_suffix(".cu8")
        meta = iq_meta(radio)
        (root / iq_rel).write_bytes(seg.raw)
        Path(str(root / iq_rel) + ".json").write_text(json.dumps({**meta, "id": entry["id"]}, indent=1))
        entry["iq"] = str(iq_rel)
        try:
            entry["rf"] = analyze(seg.raw, meta)
        except Exception as err:  # diagnostics must never cost us the recording
            entry["rf"] = {"error": str(err)}
    log = root / storage["log_dir"] / f"{day}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def prune_iq(storage: dict, root: Path = ROOT, keep_ids: set[str] = frozenset(), now: datetime | None = None) -> int:
    """Delete IQ files older than storage.iq_keep_days (0 = keep forever), except clips in keep_ids
    (the labelled ones). Returns the number of clips removed. WAVs and logs are never touched."""
    days = storage.get("iq_keep_days", 14)
    if not days:
        return 0
    cutoff = ((now or datetime.now(timezone.utc)) - timedelta(days=days)).strftime("%Y-%m-%d")
    removed = 0
    for d in (root / storage["audio_dir"]).glob("????-??-??"):
        if d.name >= cutoff:
            continue
        for f in d.glob("*.cu8"):
            if f"{d.name}T{f.stem}Z" in keep_ids:
                continue
            f.unlink(missing_ok=True)
            Path(str(f) + ".json").unlink(missing_ok=True)
            removed += 1
    return removed
