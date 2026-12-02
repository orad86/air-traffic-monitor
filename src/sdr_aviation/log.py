"""Write each captured transmission to a WAV file (and its raw IQ) and append a JSONL log line."""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from . import __version__, storage
from .audio import rms_db, write_wav
from .config import ROOT, Radio
from .radio import center_hz
from .squelch import Segment


def audio_stats(audio: np.ndarray) -> dict:
    """Level of the WAV we hand to the transcriber: too quiet or clipped both hurt."""
    return {
        "audio_rms_db": round(rms_db(audio), 1),
        "audio_clip_pct": round(100 * float(np.mean(np.abs(audio) >= 1.0)), 3),
    }


def iq_meta(radio: Radio) -> dict:
    """The sidecar of a raw IQ clip: format, rates, tuning and gain, so the clip can be demodulated later."""
    return {
        "format": "cu8",
        "rate": radio.iq_rate,
        "target_mhz": radio.frequency_mhz,
        "center_hz": center_hz(radio),
        "tune_offset_hz": radio.tune_offset_hz,
        "gain": radio.gain,
        "ppm": radio.ppm,
        "radio": asdict(radio),
        "version": __version__,
    }


def save_segment(seg: Segment, cfg: dict, root: Path = ROOT, radio: Radio | None = None) -> dict:
    """Persist a segment; return the log entry (also appended to data/log/YYYY-MM-DD.jsonl).

    With raw IQ in the segment (and [storage] save_iq) also writes <stamp>.cu8 (interleaved uint8
    I/Q, opens in inspectrum / SDR++) plus <stamp>.cu8.json (tuning, gain, rate, version) and adds IQ quality
    metrics to the entry (see iq.analyze)."""
    cid = storage.clip_id(seg.start)
    day, stamp = cid[:10], cid[11:17]
    rel = Path(cfg["storage"]["audio_dir"]) / day / f"{stamp}.wav"
    write_wav(root / rel, seg.audio, seg.sample_rate)
    entry = {
        "id": cid,
        "ts_utc": seg.start.isoformat(timespec="seconds"),
        "ts_local": seg.start.astimezone().isoformat(timespec="seconds"),
        "duration_s": round(seg.duration_s, 2),
        "peak_db": round(seg.peak_db, 1),
        "avg_db": round(seg.avg_db, 1),
        "floor_db": round(seg.floor_db, 1),
        "audio": str(rel),
        **audio_stats(seg.audio),
    }
    if seg.raw and radio and cfg["storage"]["save_iq"]:
        from .iq import analyze

        iq_rel = rel.with_suffix(".cu8")
        meta = iq_meta(radio)
        (root / iq_rel).write_bytes(seg.raw)
        storage.write_json(storage.sidecar_path(root / iq_rel), {**meta, "id": entry["id"]})
        entry["iq"] = str(iq_rel)
        try:
            entry["rf"] = analyze(seg.raw, meta)
        except Exception as err:  # diagnostics must never cost us the recording
            entry["rf"] = {"error": str(err)}
    storage.append_jsonl(storage.day_file(cfg, day, storage.CAPTURE, root), entry)
    return entry


def prune_iq(cfg: dict, root: Path = ROOT, keep_ids: set[str] = frozenset(), now: datetime | None = None) -> int:
    """Delete IQ files older than [storage] iq_keep_days (0 = keep forever), except clips in keep_ids
    (the labelled ones). Returns the number of clips removed. WAVs and logs are never touched."""
    days = cfg["storage"]["iq_keep_days"]
    if not days:
        return 0
    cutoff = ((now or datetime.now(UTC)) - timedelta(days=days)).strftime("%Y-%m-%d")
    removed = 0
    for day_dir in (root / cfg["storage"]["audio_dir"]).glob("????-??-??"):
        if day_dir.name >= cutoff:
            continue
        for f in day_dir.glob("*.cu8"):
            if storage.clip_id_of_audio(f) in keep_ids:
                continue
            f.unlink(missing_ok=True)
            storage.sidecar_path(f).unlink(missing_ok=True)
            removed += 1
    return removed
