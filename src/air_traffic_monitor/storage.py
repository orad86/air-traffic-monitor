"""Files on disk: JSONL logs, clip ids and the day files under [storage] log_dir.

Every log is JSONL: one JSON object per line, UTF-8, appended as things happen. The day files of one UTC day:

    YYYY-MM-DD.jsonl             capture log: one entry per recorded transmission (log.save_segment)
    YYYY-MM-DD.tx.jsonl          transcripts (pipeline.process_entry)
    YYYY-MM-DD.transcript.jsonl  analysed transcript documents (picture.Tracker.ingest; see schema.py)
    YYYY-MM-DD.xpdr.jsonl        transponder bursts (transponder.log_burst)

A clip id is the UTC start time of the transmission, 2026-12-01T094451Z; its audio is <audio_dir>/2026-12-01/094451.wav.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from .config import ROOT

CAPTURE, TX, TRANSCRIPT, XPDR = "", ".tx", ".transcript", ".xpdr"  # day-file kinds (the part before .jsonl)
CLIP_ID_FORMAT = "%Y-%m-%dT%H%M%SZ"


def read_jsonl(path: Path) -> list[dict]:
    """All rows of a JSONL file, in order ([] when it does not exist)."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    """Append one row (creating the file and its folder)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, doc: dict, indent: int | None = 1) -> None:
    """Write a JSON document (UTF-8, creating the folder)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    """Read a JSON document (UTF-8)."""
    return json.loads(path.read_text(encoding="utf-8"))


def clip_id(start: datetime) -> str:
    """2026-12-01T094451Z for a transmission that started at 09:44:51 UTC."""
    return start.astimezone(UTC).strftime(CLIP_ID_FORMAT)


def clip_time(cid: str) -> datetime:
    """The UTC start time of a clip id (the inverse of clip_id)."""
    return datetime.strptime(cid[:18], CLIP_ID_FORMAT).replace(tzinfo=UTC)


def clip_id_of_audio(path: Path) -> str:
    """The clip id of an audio file: <audio_dir>/2026-12-01/094451.wav (or .cu8) -> 2026-12-01T094451Z."""
    return f"{path.parent.name}T{path.stem[:6]}Z"


def sidecar_path(cu8: Path) -> Path:
    """The metadata file next to a raw IQ clip: HHMMSS.cu8 -> HHMMSS.cu8.json (tuning, gain, rate, version)."""
    return cu8.with_name(cu8.name + ".json")


def log_dir(cfg: dict, root: Path = ROOT) -> Path:
    """The folder that holds the day files."""
    return root / cfg["storage"]["log_dir"]


def day_file(cfg: dict, day: str, kind: str, root: Path = ROOT) -> Path:
    """The log of one UTC day (YYYY-MM-DD) and kind (CAPTURE, TX, TRANSCRIPT, XPDR)."""
    return log_dir(cfg, root) / f"{day}{kind}.jsonl"


def day_files(cfg: dict, kind: str, root: Path = ROOT) -> list[Path]:
    """Every day file of a kind, oldest day first."""
    return sorted(log_dir(cfg, root).glob(f"????-??-??{kind}.jsonl"))


def read_days(cfg: dict, kind: str, root: Path = ROOT) -> list[dict]:
    """The rows of every day file of a kind, oldest day first."""
    return [row for p in day_files(cfg, kind, root) for row in read_jsonl(p)]
