"""Live capture: rtl_fm -> adaptive squelch -> WAV + JSONL per transmission."""
from __future__ import annotations

from collections.abc import Callable
from itertools import islice

from . import config, radio
from .log import save_segment
from .squelch import Squelch


def run_capture(cfg: dict, on_entry: Callable[[dict], None] = lambda e: None,
                max_seconds: float | None = None) -> int:
    """Capture until interrupted (or max_seconds). Returns number of transmissions saved."""
    r = config.radio(cfg)
    sq = Squelch(cfg["squelch"], r.sample_rate)
    blocks = radio.stream_levels(r)
    if max_seconds:
        blocks = islice(blocks, int(max_seconds / 0.1))
    saved = 0
    for block, level in blocks:
        seg = sq.feed(block, level)
        if seg:
            on_entry(save_segment(seg, cfg["storage"]))
            saved += 1
    return saved
