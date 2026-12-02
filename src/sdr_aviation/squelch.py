"""Adaptive squelch: turns a stream of fixed-size audio blocks into transmission segments.

Pure logic (no I/O) so it can be tested on synthetic signals.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np


@dataclass
class Segment:
    """One recorded transmission: its audio, when it started, its levels and (optionally) the raw IQ of the same
    span."""

    audio: np.ndarray  # float32 mono
    sample_rate: int
    start: datetime  # UTC, start of audio (including pre-roll)
    peak_db: float
    avg_db: float
    floor_db: float
    raw: bytes | None = None  # raw IQ for exactly the same span (when the radio provides it)

    @property
    def duration_s(self) -> float:
        """Length of the audio in seconds."""
        return len(self.audio) / self.sample_rate


def block_db(block: np.ndarray) -> float:
    """RMS level of a block of samples in dB."""
    rms = float(np.sqrt(np.mean(block.astype(np.float64) ** 2)))
    return 20 * np.log10(max(rms, 1e-9))


class Squelch:
    """Adaptive squelch: learns the noise floor, opens when a block is open_db above it,
    closes after hang_s of quiet and returns the transmission (with pre-roll and tail) as a Segment."""

    def __init__(self, cfg: dict, sample_rate: int, block_s: float = 0.1, clock=lambda: datetime.now(UTC)):
        self.sr, self.block_s, self.clock = sample_rate, block_s, clock
        self.open_db = cfg["open_db"]
        self.close_db = cfg["open_db"] - cfg["close_margin_db"]
        self.hang = round(cfg["hang_s"] / block_s)
        self.min_blocks = round(cfg["min_duration_s"] / block_s)
        self.max_blocks = round(cfg["max_duration_s"] / block_s)
        self.warmup = round(cfg["warmup_s"] / block_s)
        self.levels: deque[float] = deque(maxlen=round(cfg["noise_window_s"] / block_s))
        self.preroll: deque[tuple[np.ndarray, bytes | None]] = deque(maxlen=max(1, round(cfg["preroll_s"] / block_s)))
        self.tail_blocks = round(cfg["tail_s"] / block_s)
        self.n = 0  # blocks since start (or since the last rewarm)
        self.keep_floor = False  # after a rewarm: the warm-up blocks do not update the noise floor
        self.idle_blocks = 0  # consecutive idle blocks (carrier absent, past warm-up)
        self.floor = float("nan")
        self._reset()

    @property
    def idle_s(self) -> float:
        """Seconds the channel has been quiet (0 during warm-up or while a transmission is open)."""
        return 0.0 if self.active else self.idle_blocks * self.block_s

    def rewarm(self) -> None:
        """The radio was retuned away and back: keep the noise floor, but ignore the start-up transient again."""
        self.n = 0
        self.keep_floor = bool(self.levels)  # the transient is not noise: do not learn the floor from it
        self.idle_blocks = 0
        self.preroll.clear()
        self._reset()

    def _reset(self) -> None:
        self.active = False
        self.blocks: list[np.ndarray] = []
        self.raws: list[bytes | None] = []
        self.dbs: list[float] = []
        self.quiet = 0
        self.lead = 0  # pre-roll blocks at the start of self.blocks (not counted in self.dbs)
        self.start: datetime | None = None
        self.floor_at_open = self.floor

    def feed(self, block: np.ndarray, level_db: float | None = None, raw: bytes | None = None) -> Segment | None:
        """Process one block; return a finished Segment when a transmission ends.

        level_db: signal level to squelch on (RF power); defaults to the audio block's own level.
        raw: the raw IQ bytes behind this block; kept in step with the audio and returned in Segment.raw."""
        self.n += 1
        db = block_db(block) if level_db is None else level_db
        if self.n <= self.warmup:
            self.idle_blocks = 0
            if not self.keep_floor:
                self.levels.append(db)
                self.floor = float(np.percentile(self.levels, 20))
            return None

        if not self.active:
            if db > self.floor + self.open_db:
                self.idle_blocks = 0
                self.active = True
                self.floor_at_open = self.floor
                lead = list(self.preroll)
                self.start = self.clock() - timedelta(seconds=(len(lead) + 1) * self.block_s)
                self.lead = len(lead)
                self.blocks = [b for b, _ in lead] + [block]
                self.raws = [r for _, r in lead] + [raw]
                self.dbs = [db]
                self.quiet = 0
                return None
            # idle: track the noise floor, remember audio for pre-roll
            self.idle_blocks += 1
            self.levels.append(db)
            self.floor = float(np.percentile(self.levels, 20))
            self.preroll.append((block, raw))
            return None

        self.blocks.append(block)
        self.raws.append(raw)
        self.dbs.append(db)
        self.quiet = self.quiet + 1 if db < self.floor_at_open + self.close_db else 0
        if self.quiet >= self.hang or len(self.dbs) >= self.max_blocks:
            return self._finish()
        return None

    def _finish(self) -> Segment | None:
        voiced = len(self.dbs) - self.quiet
        seg = None
        if voiced >= self.min_blocks:
            keep = self.lead + voiced + self.tail_blocks  # pre-roll + speech + a short tail; the silent hang is cut
            raws = self.raws[:keep]
            seg = Segment(
                np.concatenate(self.blocks[:keep]).astype(np.float32),
                self.sr,
                self.start,
                max(self.dbs),
                float(np.mean(self.dbs[:voiced])),
                self.floor_at_open,
                b"".join(raws) if raws and all(r is not None for r in raws) else None,
            )
        self.preroll.clear()
        self._reset()
        return seg
