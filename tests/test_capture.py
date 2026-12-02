import numpy as np

from air_traffic_monitor import capture, config

CFG = config.load() | {"transponder": dict(config.load()["transponder"], enabled=True, quiet_s=8, interval_s=60)}
BLOCK = np.zeros(1600, dtype=np.float32)
QUIET, LOUD = -60.0, -30.0


def stream(*phases, on_block=None):
    """Generator of (block, level, raw); phases are (level_db, n_blocks)."""

    def gen(_radio):
        for level, n in phases:
            for _ in range(n):
                if on_block:
                    on_block()
                yield BLOCK, level, None

    return gen


def run(monkeypatch, factories, clock=lambda: 0.0, **kw):
    entries, logged, bursts = [], [], []
    monkeypatch.setattr(capture, "_prune", lambda cfg: None)
    monkeypatch.setattr(capture, "save_segment", lambda seg, cfg, radio=None: {"id": "x", "dur": seg.duration_s})
    monkeypatch.setattr(capture.transponder, "log_burst", lambda rec, cfg, root=None: logged.append(rec))
    it = iter(factories)

    def burst_fn(cfg):
        bursts.append(1)
        return {"ts": "2026-12-01T09:00:00+00:00", "aircraft": []}

    n = capture.run_capture(
        CFG, entries.append, stream_factory=lambda r: next(it)(r), burst_fn=burst_fn, clock=clock, **kw
    )
    return n, entries, logged, bursts


def test_burst_only_after_the_channel_was_quiet(monkeypatch):
    # 30 warm-up blocks, then 79 idle blocks (7.9 s): not yet quiet for 8 s
    n, _, logged, bursts = run(monkeypatch, [stream((QUIET, 109))])
    assert bursts == [] and logged == []
    # one more block reaches 8 s: burst, then the second stream ends the run
    _, _, logged, bursts = run(monkeypatch, [stream((QUIET, 111)), stream((QUIET, 5))])
    assert len(bursts) == 1 and len(logged) == 1


def test_no_burst_while_a_transmission_is_open_and_call_is_saved(monkeypatch):
    # warm-up, short quiet (3 s), a 12 s call, then silence: the burst must come after the call, not during it
    monkeypatch.setattr(capture, "_prune", lambda cfg: None)
    n, entries, logged, bursts = run(monkeypatch, [stream((QUIET, 60), (LOUD, 120), (QUIET, 130)), stream((QUIET, 3))])
    assert n == 1 and len(entries) == 1 and entries[0]["dur"] > 10
    assert len(bursts) == 1


def test_warmup_is_reapplied_after_a_burst(monkeypatch):
    # after the burst the first blocks are a loud retune transient: they must not become a transmission
    n, entries, _, bursts = run(monkeypatch, [stream((QUIET, 120)), stream((LOUD, 20), (QUIET, 60))])
    assert len(bursts) == 1 and n == 0 and entries == []


def test_interval_between_bursts(monkeypatch):
    t, count = [0.0], [0]

    def tick():  # in the second stream, the clock jumps 100 s after 130 blocks
        count[0] += 1
        if count[0] == 130:
            t[0] = 100.0

    # burst 1 at t=0 (after block 110). Stream 2 is quiet enough again from its block 110 on, but the interval
    # (60 s) has not passed; once the clock jumps (block 130 of stream 2) burst 2 follows.
    streams = [stream((QUIET, 120)), stream((QUIET, 200), on_block=tick), stream((QUIET, 5))]
    _, _, _, bursts = run(monkeypatch, streams, clock=lambda: t[0])
    assert len(bursts) == 2 and count[0] < 150  # burst 2 came right after the jump, not at the end of the stream


def test_failed_burst_never_stops_capture_and_disables_after_three(monkeypatch):
    monkeypatch.setattr(capture, "_prune", lambda cfg: None)
    monkeypatch.setattr(capture.transponder, "log_burst", lambda *a, **k: None)
    errors, calls, t = [], [], [0.0]

    def boom(cfg):
        calls.append(1)
        raise RuntimeError("dump1090 stopped (is the dongle busy or unplugged?)")

    def tick():
        t[0] += 100.0
        return t[0]

    streams = iter([stream((QUIET, 120)) for _ in range(6)] + [stream((QUIET, 5))])
    capture.run_capture(
        CFG, on_traffic=errors.append, stream_factory=lambda r: next(streams)(r), burst_fn=boom, clock=tick
    )
    assert len(calls) == 3 and any("disabled" in e.get("error", "") for e in errors)


def test_disabled_never_bursts(monkeypatch):
    cfg = CFG | {"transponder": dict(CFG["transponder"], enabled=False)}
    monkeypatch.setattr(capture, "_prune", lambda c: None)
    bursts = []
    capture.run_capture(cfg, stream_factory=lambda r: stream((QUIET, 300))(r), burst_fn=lambda c: bursts.append(1))
    assert bursts == []


def test_voice_reopens_when_the_dongle_is_still_busy_after_a_burst(monkeypatch):
    def busy(_radio):
        raise RuntimeError("rtl_sdr stopped (is the dongle busy or unplugged?)")
        yield  # pragma: no cover

    waits = []
    n, entries, _, bursts = run(
        monkeypatch,
        [stream((QUIET, 111)), busy, busy, stream((QUIET, 30), (LOUD, 20), (QUIET, 30))],
        sleep=waits.append,
    )
    assert len(bursts) == 1 and waits == [1.0, 2.0]
    assert n == 1 and len(entries) == 1  # the call after the busy reopen is still captured


def test_a_failing_stream_before_any_burst_still_raises(monkeypatch):
    import pytest

    def broken(_radio):
        raise RuntimeError("no dongle")
        yield  # pragma: no cover

    with pytest.raises(RuntimeError, match="no dongle"):
        run(monkeypatch, [broken], sleep=lambda s: None)
