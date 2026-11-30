import json
from datetime import datetime, timedelta, timezone

from sdr_aviation import config, picture
from sdr_aviation.replay import SimClock, load_records, run_replay

T0 = datetime(2026, 11, 30, 6, 0, tzinfo=timezone.utc)
CFG = config.load() | {"storage": {"audio_dir": "a", "log_dir": "l"}}


class FakeReal:
    """Controllable monotonic clock; sleeping advances it."""
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t
    def sleep(self, s): self.t += s


def rec(minute, cs="CSN", dur=3.0):
    return {"id": f"2026-11-30T06{minute:02d}00Z", "ts_utc": (T0 + timedelta(minutes=minute)).isoformat(), "ts_local": "", "duration_s": dur,
            "audio": f"data/audio/x/{minute}.wav", "text": "x", "speaker": "aircraft", "callsign": cs, "reply_to": None, "intent": "i",
            "summary_en": "s", "phase": "inbound", "zone": None, "position_point": "ARENA", "runway": None, "circuit_side": None,
            "distance_nm": None, "altitude_ft": None, "origin": None, "destination": None, "aircraft_type": None, "position_note": None,
            "runway_in_use": None, "wind": None, "qnh": None, "airport_ops": None, "confidence": "high"}


def test_simclock_runs_fast_and_never_goes_backwards():
    real = FakeReal(); c = SimClock(T0, 10, real)
    real.t = 6; assert c.now() == T0 + timedelta(seconds=60)
    c.jump_to(T0); assert c.now() == T0 + timedelta(seconds=60)                  # earlier target ignored
    c.jump_to(T0 + timedelta(minutes=30)); assert c.now() == T0 + timedelta(minutes=30)


def test_replay_builds_the_picture_in_order_and_skips_idle_gaps(tmp_path):
    t = picture.Tracker(CFG, root=tmp_path); real = FakeReal(); sleeps = []
    def sleep(s): sleeps.append(s); real.sleep(s)
    recs = [rec(0, "CSN"), rec(1, "CWK"), rec(120, "CSN")]                       # a two-hour quiet gap before the last call
    n = run_replay(t, recs, speed=10, idle_cap_s=4, sleep=sleep, real=real)
    assert n == 3 and max(sleeps) <= 4.0 + 1e-9                                  # 2 h at 10x would be 12 min; capped to 4 s
    s = t.snapshot()
    assert {a["callsign"] for a in s["aircraft"]} == {"CSN", "CWK"} and len(s["feed"]) == 3
    assert s["replay"] == {"speed": 10, "done": True} and s["now"].startswith("2026-11-30T08:00")   # simulated clock, frozen at the end


def test_load_records_sorted_and_filtered(tmp_path):
    d = tmp_path / "l"; d.mkdir()
    (d / "2026-11-30.picture.jsonl").write_text("\n".join(json.dumps(rec(m)) for m in (5, 1)) + "\n")
    (d / "2026-12-01.picture.jsonl").write_text(json.dumps(rec(0) | {"ts_utc": "2026-12-01T06:00:00+00:00"}) + "\n")
    all_ = load_records(CFG, tmp_path)
    assert [r["ts_utc"][:16] for r in all_] == ["2026-11-30T06:01", "2026-11-30T06:05", "2026-12-01T06:00"]
    assert len(load_records(CFG, tmp_path, day="2026-11-30")) == 2


def test_retranscribing_apply_uses_new_text_in_order_and_survives_errors(tmp_path):
    from sdr_aviation.replay import retranscribing_apply

    class FakeTracker:
        def __init__(self): self.rows = []
        def ingest(self, row): self.rows.append(row)

    recs = [rec(m) | {"audio": f"a/{m}.wav"} for m in (0, 1, 2)]

    def fake_transcribe(path, cfg):
        if path.name == "1.wav": raise RuntimeError("api down")
        return "" if path.name == "2.wav" else f"text of {path.name}"

    t, logs = FakeTracker(), []
    apply = retranscribing_apply(t, recs, CFG, fake_transcribe, workers=2, log=logs.append)
    for r in recs: apply(r)
    assert [r["text"] for r in t.rows] == ["text of 0.wav"]            # error logged, empty text skipped
    assert logs and "api down" in logs[0]
    apply.pool.shutdown()
