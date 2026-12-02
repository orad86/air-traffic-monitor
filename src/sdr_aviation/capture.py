"""Live capture: radio -> adaptive squelch -> WAV (+ raw IQ) + JSONL per transmission.

The single dongle is time-shared: while the frequency is quiet, the voice stream is paused for a short burst on
1090 MHz (transponder traffic, see transponder.py) and then resumed. A burst never starts while a transmission is open
or hanging, so a call is never cut; voice is simply not heard for ~dwell_s + retune time.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from . import config, radio, transponder
from .log import prune_iq, save_segment
from .squelch import Squelch

BLOCK_S = 0.1
REOPEN_TRIES = 5  # after a burst the dongle can still be busy for a moment: retry opening the voice stream
REOPEN_WAIT_S = 1.0  # first wait; it grows with each try


def _prune(cfg: dict) -> None:
    from .evaluate import load_labels

    prune_iq(cfg, keep_ids=set(load_labels()))


def run_capture(
    cfg: dict,
    on_entry: Callable[[dict], None] = lambda e: None,
    max_seconds: float | None = None,
    on_traffic: Callable[[dict], None] = lambda rec: None,
    stream_factory=None,
    burst_fn=None,
    clock=time.monotonic,
    sleep=time.sleep,
) -> int:
    """Capture until interrupted (or max_seconds of voice). Returns number of transmissions saved.

    on_traffic gets each burst record ({"ts", "aircraft"}) or {"error": text} when a burst failed."""
    tuning = config.radio(cfg)
    sq = Squelch(cfg["squelch"], tuning.sample_rate, block_s=BLOCK_S)
    transponder_cfg = cfg["transponder"]
    bursts_on = transponder_cfg["enabled"]
    stream_factory = stream_factory or radio.stream_demod
    burst_fn = burst_fn or (lambda c: transponder.scan(c))
    max_blocks = int(max_seconds / BLOCK_S) if max_seconds else None
    last_burst, failures, n, saved = float("-inf"), 0, 0, 0
    after_burst, reopen_tries = False, 0
    _prune(cfg)

    def burst_due() -> bool:
        return (
            bursts_on
            and not sq.active
            and sq.idle_s >= transponder_cfg["quiet_s"]
            and clock() - last_burst >= transponder_cfg["interval_s"]
        )

    while True:
        stream, got_block = None, False
        try:
            stream = stream_factory(tuning)
            for block, level, raw in stream:
                got_block, reopen_tries = True, 0
                seg = sq.feed(block, level, raw)
                if seg:
                    on_entry(save_segment(seg, cfg, radio=tuning))
                    saved += 1
                    if saved % 50 == 0:
                        _prune(cfg)
                n += 1
                if max_blocks and n >= max_blocks:
                    return saved
                if burst_due():
                    break
            else:
                return saved  # stream ended (only happens with a finite fake stream)
        except Exception:
            if not (after_burst and not got_block and reopen_tries < REOPEN_TRIES):
                raise
            reopen_tries += 1  # the dongle is not free yet after the burst: wait and reopen, voice must go on
            sleep(REOPEN_WAIT_S * reopen_tries)
            sq.rewarm()  # the new stream starts with its own transient
            continue
        finally:
            getattr(stream, "close", lambda: None)()  # releases the dongle before the burst
        after_burst, last_burst = True, clock()
        try:
            burst = burst_fn(cfg)
            transponder.log_burst(burst, cfg)
            failures = 0
            on_traffic(burst)
        except Exception as err:  # a failed burst must never stop the voice capture
            failures += 1
            on_traffic({"error": str(err)})
            if failures >= 3:
                bursts_on = False
                on_traffic({"error": "transponder bursts disabled after 3 failures"})
        sq.rewarm()
