"""Transcribe captured transmissions; results go to data/log/YYYY-MM-DD.tx.jsonl."""

from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

from .config import ROOT
from .transcribe import transcribe_clip


def tx_path(entry_id: str, log_dir: str = "data/log", root: Path = ROOT) -> Path:
    return root / log_dir / f"{entry_id[:10]}.tx.jsonl"


def process_entry(entry: dict, cfg: dict, api=None, root: Path = ROOT, hints: list[str] | None = None) -> dict:
    """Transcribe one capture-log entry (every call of the clip) and append the result to the day's .tx.jsonl.
    `hints`: nearby callsigns for the speech prompt (only with [transponder] stt_hints)."""
    text, extra = transcribe_clip(root / entry["audio"], cfg, api, callsigns=hints)
    row = {
        "id": entry["id"],
        "ts_utc": entry["ts_utc"],
        "ts_local": entry["ts_local"],
        "duration_s": entry["duration_s"],
        "audio": entry["audio"],
        "text": text,
    } | extra
    path = tx_path(entry["id"], cfg["storage"]["log_dir"], root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def pending_picture(cfg: dict, root: Path = ROOT) -> list[dict]:
    """Transcribed rows that the picture tracker has not analysed yet."""
    log_dir = root / cfg["storage"]["log_dir"]
    done = set()
    for p in log_dir.glob("*.transcript.jsonl"):
        done |= {json.loads(line)["clip"] for line in p.read_text(encoding="utf-8").splitlines() if line}
    out = []
    for p in sorted(log_dir.glob("*.tx.jsonl")):
        lines = filter(None, p.read_text(encoding="utf-8").splitlines())
        out += [r for r in map(json.loads, lines) if r["id"] not in done and r["text"]]
    return out


def pending(cfg: dict, root: Path = ROOT) -> list[dict]:
    """Capture-log entries that have no transcript yet."""
    log_dir = root / cfg["storage"]["log_dir"]
    done = set()
    for p in log_dir.glob("*.tx.jsonl"):
        done |= {json.loads(line)["id"] for line in p.read_text(encoding="utf-8").splitlines() if line}
    out = []
    for p in sorted(log_dir.glob("????-??-??.jsonl")):
        lines = filter(None, p.read_text(encoding="utf-8").splitlines())
        out += [e for e in map(json.loads, lines) if e["id"] not in done]
    return out


class Worker:
    """Background thread: feed entries with .submit(); results reported through on_result."""

    def __init__(self, cfg, on_result=lambda row: None, on_error=lambda e, err: None, tracker=None):
        self.cfg, self.on_result, self.on_error, self.tracker = cfg, on_result, on_error, tracker
        self.q: queue.Queue = queue.Queue()
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def submit(self, entry: dict) -> None:
        self.q.put(entry)

    def _loop(self) -> None:
        while (entry := self.q.get()) is not None:
            try:
                hints = (
                    self.tracker.nearby_callsigns() if self.tracker and self.cfg["transponder"]["stt_hints"] else None
                )
                row = process_entry(entry, self.cfg, hints=hints)
                self.on_result(row)
                if self.tracker and row["text"]:
                    for rec in self.tracker.ingest(row):  # one record per message of the clip
                        self.on_result(rec | {"_analysed": True})
            except Exception as err:  # keep the worker alive on API/network errors
                self.on_error(entry, err)

    def close(self, timeout: float = 60) -> int:
        """Finish the queued entries, then stop. Returns how many were left when the timeout ran out (they stay in
        the capture log: `transcribe-log` picks them up)."""
        self.q.put(None)
        self.t.join(timeout=timeout)
        return max(0, self.q.qsize() - 1) if self.t.is_alive() else 0
