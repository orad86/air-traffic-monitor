"""Replay recorded traffic on the dashboard with a simulated clock.

Records are fed to a Tracker in time order. The simulated clock runs `speed` times faster than real time and
jumps over idle stretches (longer than `idle_cap_s` real seconds), so a morning of traffic plays in minutes.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path

from .config import ROOT


class SimClock:
    def __init__(self, start: datetime, speed: float, real=time.monotonic):
        self.speed, self._real, self._base, self._t0 = speed, real, start, real()

    def now(self) -> datetime:
        return self._base + timedelta(seconds=(self._real() - self._t0) * self.speed)

    def jump_to(self, t: datetime) -> None:
        if t > self.now():                      # never go backwards
            self._base, self._t0 = t, self._real()


def load_records(cfg: dict, root: Path = ROOT, day: str | None = None, fresh: bool = False) -> list[dict]:
    """Stored analyses (`*.picture.jsonl`), or with fresh=True the transcripts (`*.tx.jsonl`) to re-analyse."""
    pattern = "*.tx.jsonl" if fresh else "*.picture.jsonl"
    out = []
    for p in (root / cfg["storage"]["log_dir"]).glob(pattern):
        out += [r for r in map(json.loads, filter(None, p.read_text(encoding="utf-8").splitlines()))
                if (not day or r["ts_utc"].startswith(day)) and (not fresh or r.get("text"))]
    return sorted(out, key=lambda r: r["ts_utc"])


def load_captures(cfg: dict, root: Path = ROOT, day: str | None = None) -> list[dict]:
    """Every recorded transmission (the capture log), including clips that were never transcribed."""
    out = []
    for p in (root / cfg["storage"]["log_dir"]).glob("????-??-??.jsonl"):
        out += [r for r in map(json.loads, filter(None, p.read_text(encoding="utf-8").splitlines()))
                if not day or r["ts_utc"].startswith(day)]
    return sorted(out, key=lambda r: r["ts_utc"])


def retranscribing_apply(tracker, records: list[dict], cfg: dict, transcribe_fn, workers: int = 4, log=print):
    """apply() for run_replay that transcribes each recording with the *current* prompt and analyses it with the
    current rules. Transcription runs ahead in a few threads (like a live queue); analysis stays in order."""
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(workers)
    futures = {r["id"]: pool.submit(transcribe_fn, ROOT / r["audio"], cfg) for r in records}

    def apply(rec: dict) -> None:
        try:
            text = futures[rec["id"]].result()
        except Exception as err:                 # a failed API call must not stop the replay
            log(f"   transcription failed for {rec['audio']}: {err}")
            return
        if text:
            tracker.ingest(rec | {"text": text})

    apply.pool = pool
    return apply


def arrival(rec: dict) -> datetime:
    """When a call 'arrives' on screen: the end of the recording."""
    return datetime.fromisoformat(rec["ts_utc"]) + timedelta(seconds=rec.get("duration_s") or 0)


def run_replay(tracker, records: list[dict], speed: float = 10, idle_cap_s: float = 4, apply=None,
               sleep=time.sleep, real=time.monotonic, stop=None) -> int:
    """Feed records to the tracker in time order. Returns how many were replayed."""
    if not records:
        return 0
    apply = apply or tracker._apply
    clock = SimClock(arrival(records[0]) - timedelta(seconds=3), speed, real)
    tracker.clock, tracker.replay = clock.now, {"speed": speed}
    n = 0
    for rec in records:
        if stop is not None and stop.is_set():
            break
        t = arrival(rec)
        wait = (t - clock.now()).total_seconds() / speed
        if wait > idle_cap_s:                   # skip the idle part of a long quiet stretch
            clock.jump_to(t - timedelta(seconds=idle_cap_s * speed))
            wait = idle_cap_s
        if wait > 0:
            sleep(wait)
        clock.jump_to(t)
        apply(rec)
        n += 1
    end = clock.now()                                   # replay over: freeze the clock so the picture does not fade away
    tracker.clock, tracker.replay = (lambda: end), {"speed": speed, "done": True}
    return n
