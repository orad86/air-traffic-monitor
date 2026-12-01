"""Live capture: radio -> adaptive squelch -> WAV (+ raw IQ) + JSONL per transmission."""
from __future__ import annotations

from collections.abc import Callable
from itertools import islice

from . import config, radio
from .log import prune_iq, save_segment
from .squelch import Squelch


def _prune(cfg: dict) -> None:
    from .evaluate import load_labels

    prune_iq(cfg["storage"], keep_ids=set(load_labels()))


def run_capture(cfg: dict, on_entry: Callable[[dict], None] = lambda e: None,
                max_seconds: float | None = None) -> int:
    """Capture until interrupted (or max_seconds). Returns number of transmissions saved."""
    r = config.radio(cfg)
    sq = Squelch(cfg["squelch"], r.sample_rate)
    blocks = radio.stream_levels(r)
    if max_seconds:
        blocks = islice(blocks, int(max_seconds / 0.1))
    _prune(cfg)
    saved = 0
    for block, level, raw in blocks:
        seg = sq.feed(block, level, raw)
        if seg:
            on_entry(save_segment(seg, cfg["storage"], radio=r))
            saved += 1
            if saved % 50 == 0:
                _prune(cfg)
    return saved
