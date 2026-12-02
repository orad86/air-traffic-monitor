"""Replay recorded traffic on the dashboard with a simulated clock.

Records are fed to a Tracker in time order. The simulated clock runs `speed` times faster than real time and
jumps over idle stretches (longer than `idle_cap_s` real seconds), so a morning of traffic plays in minutes.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from . import storage
from .config import ROOT


class SimClock:
    """A clock that runs `speed` times faster than real time, and can be paused, re-timed and moved forward.

    Thread-safe: the replay thread moves it while the web thread pauses it or changes its speed."""

    def __init__(self, start: datetime, speed: float, real=time.monotonic):
        self.speed, self.paused, self._real, self._base, self._t0 = speed, False, real, start, real()
        self._lock = threading.Lock()

    def now(self) -> datetime:
        """The simulated time now."""
        with self._lock:
            return self._now()

    def _now(self) -> datetime:
        if self.paused:
            return self._base
        return self._base + timedelta(seconds=(self._real() - self._t0) * self.speed)

    def set_speed(self, speed: float) -> None:
        """Change the speed (simulated seconds per real second) without moving the simulated time."""
        with self._lock:
            self._base, self._t0 = self._now(), self._real()
            self.speed = speed

    def pause(self) -> None:
        """Stop the simulated time."""
        with self._lock:
            self._base, self._t0 = self._now(), self._real()
            self.paused = True

    def resume(self) -> None:
        """Let the simulated time run again (a no-op when it already runs)."""
        with self._lock:
            if self.paused:  # resuming a running clock must not move it back to where it was last paused
                self._t0, self.paused = self._real(), False

    def jump_to(self, moment: datetime) -> None:
        """Move the simulated time forward to `moment` (never backwards)."""
        with self._lock:
            if moment > self._now():  # never go backwards
                self._base, self._t0 = moment, self._real()


def load_records(cfg: dict, root: Path = ROOT, day: str | None = None, fresh: bool = False) -> list[dict]:
    """Stored analyses: one flat record per message (from `*.transcript.jsonl`), or with fresh=True the transcripts
    (`*.tx.jsonl`) to re-analyse."""
    from . import schema

    if fresh:
        out = [r for r in storage.read_days(cfg, storage.TX, root) if r.get("text")]
    else:
        out = [r for doc in storage.read_days(cfg, storage.TRANSCRIPT, root) for r in schema.flat_records(doc)]
    return sorted((r for r in out if not day or r["ts_utc"].startswith(day)), key=lambda r: r["ts_utc"])


def from_local(records: list[dict], hhmm: str) -> list[dict]:
    """The records that start at or after hh:mm (local time) of the first record's day: replay from that moment on."""
    hours, minutes = map(int, hhmm.split(":"))
    cutoff = datetime.fromisoformat(records[0]["ts_local"]).replace(hour=hours, minute=minutes, second=0, microsecond=0)
    return [r for r in records if datetime.fromisoformat(r["ts_utc"]) >= cutoff]


def until_local(records: list[dict], hhmm: str) -> list[dict]:
    """The records that have arrived by hh:mm (local time) of the first record's day:
    replay up to that moment and stop."""
    hours, minutes = map(int, hhmm.split(":"))
    cutoff = datetime.fromisoformat(records[0]["ts_local"]).replace(hour=hours, minute=minutes, second=0, microsecond=0)
    return [r for r in records if arrival(r) <= cutoff]


def load_captures(cfg: dict, root: Path = ROOT, day: str | None = None) -> list[dict]:
    """Every recorded transmission (the capture log), including clips that were never transcribed."""
    out = storage.read_days(cfg, storage.CAPTURE, root)
    return sorted((r for r in out if not day or r["ts_utc"].startswith(day)), key=lambda r: r["ts_utc"])


def retranscribing_apply(tracker, records: list[dict], cfg: dict, transcribe_fn, workers: int = 4, log=print):
    """apply() for run_replay that transcribes each recording with the *current* prompt and analyses it with the
    current rules. Transcription runs ahead in a few threads (like a live queue); analysis stays in order."""
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(workers)
    futures = {r["id"]: pool.submit(transcribe_fn, ROOT / r["audio"], cfg) for r in records}

    def apply(record: dict) -> dict | None:
        try:
            res = futures[record["id"]].result()
            text, extra = res if isinstance(res, tuple) else (res, {})  # transcribe_clip: (text, extra)
        except Exception as err:  # a failed API call must not stop the replay
            log(f"   transcription failed for {record['audio']}: {err}")
            return None
        if text:
            return tracker.ingest(record | {"text": text} | extra)  # a list: one record per message
        return None

    apply.pool = pool
    return apply


def arrival(record: dict) -> datetime:
    """When a call 'arrives' on screen: the end of the recording."""
    return datetime.fromisoformat(record["ts_utc"]) + timedelta(seconds=record.get("duration_s") or 0)


class Replay:
    """Plays records into a Tracker in time order and can be controlled while it runs.

    The simulated clock runs `speed` times faster than real time and skips quiet stretches longer than `idle_cap_s`
    real seconds. control() pauses, resumes, changes speed, steps to the next call or restarts. Analyses are cached,
    so replaying a call a second time costs no API calls."""

    def __init__(
        self,
        tracker,
        records: list[dict],
        speed: float = 10,
        idle_cap_s: float = 4,
        apply=None,
        sleep=time.sleep,
        real=time.monotonic,
        stop=None,
    ):
        self.tracker, self.records, self.idle_cap_s = tracker, records, idle_cap_s
        self.speed, self._apply_fn = float(speed), apply or tracker.apply
        self._sleep, self._real, self._stop = sleep, real, stop
        self._lock, self._cache = threading.RLock(), {}
        self._restart = self._next = False
        self._user_paused = self._busy = False  # the user's pause, and the automatic stop while a clip is analysed
        self._preparing: list[int] | None = None  # [done, total] while the clips are being analysed up front
        self.index, self.done = 0, False
        self._new_clock()
        tracker.replay = self.status

    # ---- state ----------------------------------------------------------
    def _start(self) -> datetime:
        return arrival(self.records[0]) - timedelta(seconds=3)

    def _new_clock(self) -> None:
        self.clock = SimClock(self._start(), self.speed, self._real)
        self.tracker.clock = self.clock.now

    def status(self) -> dict:
        # no self._lock here: the tracker calls this while holding its own lock, and run() takes the two the other way
        """The replay state for the dashboard: progress, speed, paused/running, preparing n / N."""
        span = (arrival(self.records[-1]) - self._start()).total_seconds() or 1
        pos = (self.clock.now() - self._start()).total_seconds() / span
        preparing = self._preparing  # read once: prepare() may set it to None meanwhile
        prep = {"done": preparing[0], "total": preparing[1]} if preparing else None
        return {
            "preparing": prep,
            "running": not self.clock.paused,
            "speed": self.speed,
            "paused": self._user_paused and not self.done,
            "done": self.done,
            "index": self.index,
            "total": len(self.records),
            "progress": round(min(1.0, max(0.0, pos)), 4),
        }

    ACTIONS = ("pause", "play", "toggle", "speed", "next", "restart")

    def control(self, action: str, speed: float | None = None) -> dict:
        """Apply one dashboard control. Controls are ignored while the clips are being prepared, and pause/next do
        nothing once the replay has ended. Raises ValueError for an unknown action or a speed out of range."""
        if action not in self.ACTIONS:
            raise ValueError(f"unknown replay action: {action!r} (one of {', '.join(self.ACTIONS)})")
        if action == "speed" and not (isinstance(speed, int | float) and 0 < speed <= 120):
            raise ValueError("speed must be a number above 0 and at most 120")
        with self._lock:
            if self._preparing is not None:
                pass  # the clock starts when preparing ends
            elif action == "pause" and not self.done:
                self._user_paused = True
                self.clock.pause()
            elif action == "play":
                self._user_paused = False
                if not self._busy:  # while a clip is being analysed the clock is held; thawed afterwards
                    self.clock.resume()
            elif action == "toggle" and not self.done:
                return self.control("play" if self._user_paused else "pause")
            elif action == "speed":
                self.speed = float(speed)
                self.clock.set_speed(self.speed)
            elif action == "next" and not self.done:
                self._next = True
            elif action == "restart":
                self._restart = True
        return self.status()

    def prepare(self, apply_fn, log=lambda m: None) -> None:
        """Analyse every record up front (transcription + LLM take real seconds per clip) and cache the results,
        then start the clock: playback is instant and follows the chosen speed,
        instead of crawling at API speed. `apply_fn` works on a separate tracker,
        so the dashboard stays empty meanwhile; the progress is in status()["preparing"]."""
        with self._lock:
            self.clock.pause()
            self._preparing = [0, len(self.records)]
        for i, record in enumerate(self.records, 1):
            if self._stopped():
                break
            try:
                res = apply_fn(record)
            except Exception as err:  # one failed clip must not stop the replay
                log(f"   analysis failed for {record.get('id')}: {err}")
                res = None
            self._cache[record["id"]] = (
                [res] if isinstance(res, dict) else res if isinstance(res, list) else []
            )  # failed/empty: apply nothing
            self._preparing[0] = i
        with self._lock:
            self._preparing = None
            self._user_paused = False
            self._new_clock()

    # ---- playback ---------------------------------------------------------
    def _play_one(self, record: dict) -> None:
        if record["id"] in self._cache:
            for message in self._cache[record["id"]]:
                self.tracker.apply(message)
            return
        with self._lock:  # analysing a clip (transcription + LLM) takes real seconds: simulated time must
            self._busy = True  # stand still meanwhile, or the roster, ages and fading race ahead of the radio
            self.clock.pause()
        try:
            result = self._apply_fn(record)
        finally:
            with self._lock:
                self._busy = False
                if not self._user_paused:
                    self.clock.resume()
        if isinstance(result, dict):  # one record, or a list: one per message of a clip
            result = [result]
        if isinstance(result, list):
            self._cache[record["id"]] = result

    def _stopped(self) -> bool:
        return self._stop is not None and self._stop.is_set()

    def run(self, wait_after_done: bool = False) -> int:
        """Play until the end (or, with wait_after_done, keep waiting for a restart). Returns calls played."""
        while self.records and not self._stopped():
            if self._restart:
                with self._lock:
                    self.tracker.reset()
                    self._user_paused = False
                    self.index, self.done, self._restart, self._next = 0, False, False, False
                    self._new_clock()
            if self.index >= len(self.records):
                with self._lock:
                    self.done = True
                    self.clock.pause()
                if not wait_after_done:
                    break
                self._sleep(0.1)
                continue
            record = self.records[self.index]
            at = arrival(record)
            while not (self._restart or self._stopped()):
                if self._next:
                    break
                if self.clock.paused:
                    self._sleep(0.05)
                    continue
                wait = (at - self.clock.now()).total_seconds() / self.clock.speed
                if wait <= 0:
                    break
                if wait > self.idle_cap_s:  # skip the idle part of a long quiet stretch
                    self.clock.jump_to(at - timedelta(seconds=self.idle_cap_s * self.clock.speed))
                    continue
                self._sleep(min(0.05, wait))
            if self._restart or self._stopped():
                continue
            with self._lock:
                self.clock.jump_to(at)
                self._next = False
            self._play_one(record)
            self.index += 1
        return self.index


def run_replay(
    tracker,
    records: list[dict],
    speed: float = 10,
    idle_cap_s: float = 4,
    apply=None,
    sleep=time.sleep,
    real=time.monotonic,
    stop=None,
) -> int:
    """Non-interactive replay to the end. Returns how many were replayed."""
    return Replay(tracker, records, speed, idle_cap_s, apply, sleep, real, stop).run()


def select_records(
    cfg: dict,
    day: str = "",
    start: str = "",
    until: str = "",
    fresh: bool = False,
    retranscribe: bool = False,
    root: Path = ROOT,
) -> list[dict]:
    """The records a replay plays: stored analyses, the transcripts (fresh) or the recordings (retranscribe), of one UTC
    day or all, from / until a local hh:mm of the first day. Raises LookupError with a message when nothing is left."""
    day = day or None
    records = load_captures(cfg, root, day) if retranscribe else load_records(cfg, root, day, fresh)
    if not records:
        raise LookupError("Nothing to replay: no recorded analyses found. Run `run` or `analyze-log` first.")
    if start:
        records = from_local(records, start)
    if until and records:
        records = until_local(records, until)
    if not records:
        raise LookupError("Nothing recorded in that time range.")
    return records


def build(
    cfg: dict,
    records: list[dict],
    speed: float,
    idle_cap_s: float,
    temp_root: Path,
    fresh: bool = False,
    retranscribe: bool = False,
    log=print,
):
    """(tracker, controller, play) for a replay. The tracker starts empty under temp_root (the real logs are never
    written); play() runs the replay and blocks. Analysing a clip (speech-to-text + LLM) takes real seconds, so with
    fresh/retranscribe every clip is first analysed on a SEPARATE tracker (progress shown on the dashboard), then
    played from that cache at the chosen speed."""
    from .picture import Tracker

    tracker = Tracker(cfg, root=temp_root / "live", transponder_root=ROOT)
    prep = Tracker(cfg, root=temp_root / "prep", transponder_root=ROOT) if (fresh or retranscribe) else None
    apply = prep.ingest if fresh else None
    if retranscribe:
        from .transcribe import transcribe_clip  # every call of a clip, like the live pipeline

        apply = retranscribing_apply(prep, records, cfg, transcribe_clip, log=log)
    ctrl = Replay(tracker, records, speed, idle_cap_s)

    def analyse(record: dict):
        at = arrival(record)
        prep.clock = lambda: at  # the simulated moment of this clip (roster, context)
        return apply(record)

    def play() -> None:
        if apply:
            ctrl.prepare(analyse, log=log)
        ctrl.run(wait_after_done=True)

    return tracker, ctrl, play
