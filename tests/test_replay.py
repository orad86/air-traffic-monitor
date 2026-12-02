import json
from datetime import UTC, datetime, timedelta

from air_traffic_monitor import config, picture
from air_traffic_monitor.replay import Replay, SimClock, load_records, run_replay
from tests.fakes import message

T0 = datetime(2026, 11, 30, 6, 0, tzinfo=UTC)
CFG = config.load() | {"storage": {"audio_dir": "a", "log_dir": "l"}}


class FakeReal:
    """Controllable monotonic clock; sleeping advances it."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_simclock_runs_fast_and_never_goes_backwards():
    real = FakeReal()
    c = SimClock(T0, 10, real)
    real.t = 6
    assert c.now() == T0 + timedelta(seconds=60)
    c.jump_to(T0)
    assert c.now() == T0 + timedelta(seconds=60)  # earlier target ignored
    c.jump_to(T0 + timedelta(minutes=30))
    assert c.now() == T0 + timedelta(minutes=30)


def test_replay_builds_the_picture_in_order_and_skips_idle_gaps(tmp_path):
    t = picture.Tracker(CFG, root=tmp_path)
    real = FakeReal()
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        real.sleep(s)

    recs = [message(0, "CSN"), message(1, "CWK"), message(120, "CSN")]  # a two-hour quiet gap before the last call
    n = run_replay(t, recs, speed=10, idle_cap_s=4, sleep=sleep, real=real)
    assert n == 3 and sum(sleeps) < 15  # 2 h at 10x would be 12 min; capped to ~4 s
    s = t.snapshot()
    assert {a["callsign"] for a in s["aircraft"]} == {"CSN"} and len(
        s["feed"]
    ) == 3  # CWK: nothing heard for 2 h, faded out
    assert s["replay"]["done"] and s["replay"]["speed"] == 10 and s["replay"]["index"] == 3
    assert s["now"].startswith("2026-11-30T08:00")  # simulated clock, frozen at the end


def test_load_records_sorted_and_filtered(tmp_path):
    def doc(minute, day="2026-11-30"):
        r = message(minute)
        return {
            "clip": r["id"],
            "ts_utc": r["ts_utc"].replace("2026-11-30", day),
            "ts_local": r["ts_utc"],
            "duration_s": 3.0,
            "audio": r["audio"],
            "transmissions": [
                {"n": 1, "speaker": "aircraft", "t0_s": 0.0, "t1_s": 3.0, "messages": [{"aircraft": [], "text": "x"}]}
            ],
        }

    d = tmp_path / "l"
    d.mkdir()
    (d / "2026-11-30.transcript.jsonl").write_text("\n".join(json.dumps(doc(m)) for m in (5, 1)) + "\n")
    (d / "2026-12-01.transcript.jsonl").write_text(json.dumps(doc(0, "2026-12-01")) + "\n")
    all_ = load_records(CFG, tmp_path)
    assert [r["ts_utc"][:16] for r in all_] == ["2026-11-30T06:01", "2026-11-30T06:05", "2026-12-01T06:00"]
    assert len(load_records(CFG, tmp_path, day="2026-11-30")) == 2


def test_retranscribing_apply_uses_new_text_in_order_and_survives_errors(tmp_path):
    from air_traffic_monitor.replay import retranscribing_apply

    class FakeTracker:
        def __init__(self):
            self.rows = []

        def ingest(self, row):
            self.rows.append(row)

    recs = [message(m) | {"audio": f"a/{m}.wav"} for m in (0, 1, 2)]

    def fake_transcribe(path, cfg):
        if path.name == "1.wav":
            raise RuntimeError("api down")
        return "" if path.name == "2.wav" else f"text of {path.name}"

    t, logs = FakeTracker(), []
    apply = retranscribing_apply(t, recs, CFG, fake_transcribe, workers=2, log=logs.append)
    for r in recs:
        apply(r)
    assert [r["text"] for r in t.rows] == ["text of 0.wav"]  # error logged, empty text skipped
    assert logs and "api down" in logs[0]
    apply.pool.shutdown()


def test_simclock_pause_resume_and_speed_change():
    real = FakeReal()
    c = SimClock(T0, 10, real)
    real.t = 1
    assert c.now() == T0 + timedelta(seconds=10)
    c.pause()
    real.t = 100
    assert c.now() == T0 + timedelta(seconds=10)  # frozen while paused
    c.resume()
    real.t = 101
    assert c.now() == T0 + timedelta(seconds=20)
    c.set_speed(1)
    real.t = 111
    assert c.now() == T0 + timedelta(seconds=30)  # new speed applies from now on


def test_replay_pause_step_and_resume(tmp_path):
    t = picture.Tracker(CFG, root=tmp_path)
    real = FakeReal()
    applied, steps = [], []
    recs = [message(0), message(1, "CWK"), message(2, "CAB")]

    def apply(r):
        applied.append(r["id"][-7:-1])
        return r

    def hook(s):
        steps.append(s)
        real.t += s
        n = len(steps)
        if n == 1:
            ctl.control("pause")
        if n == 6:
            assert applied == [] and ctl.status()["paused"]
            ctl.control("next")  # step while paused
        if n == 9:
            assert len(applied) == 1 and ctl.status()["paused"]
            ctl.control("play")  # then resume

    ctl = Replay(t, recs, speed=10, idle_cap_s=4, apply=apply, sleep=hook, real=real)
    ctl.run()
    assert len(applied) == 3 and ctl.status()["done"] and ctl.status()["index"] == 3


def test_replay_restart_resets_state_and_reuses_cached_analyses(tmp_path):
    import threading

    t = picture.Tracker(CFG, root=tmp_path)
    real = FakeReal()
    calls, stop, seen_done = [], threading.Event(), []
    recs = [message(0), message(1, "CWK")]

    def apply(r):
        calls.append(r["id"])
        return r

    def hook(s):
        real.t += s
        if ctl.done and not seen_done:
            seen_done.append(1)
            ctl.control("restart")
        elif seen_done and ctl.index == 2:
            stop.set()

    ctl = Replay(t, recs, speed=10, apply=apply, sleep=hook, real=real, stop=stop)
    ctl.run(wait_after_done=True)
    assert len(calls) == 2  # second pass came from the cache: no new "API calls"
    assert len(t.snapshot()["feed"]) == 2  # state was reset and rebuilt, not doubled


def test_replay_control_endpoint(tmp_path):
    from fastapi.testclient import TestClient

    from air_traffic_monitor.web.app import create_app

    t = picture.Tracker(CFG, root=tmp_path)
    ctl = Replay(t, [message(0), message(1)], speed=10)
    c = TestClient(create_app(t, root=tmp_path, replay=ctl))
    assert c.post("/api/replay", json={"action": "pause"}).json()["paused"] is True
    assert c.post("/api/replay", json={"action": "speed", "speed": 5}).json()["speed"] == 5
    assert c.post("/api/replay", json={"action": "play"}).json()["paused"] is False
    assert c.post("/api/replay", json={"action": "nonsense"}).status_code == 422
    assert c.get("/api/state").json()["replay"]["total"] == 2
    plain = TestClient(create_app(picture.Tracker(CFG, root=tmp_path), root=tmp_path))
    assert plain.post("/api/replay", json={"action": "pause"}).status_code == 404


def test_retranscribing_apply_accepts_transcribe_clip_results(tmp_path):
    """The replay must follow the live transcription rules: transcribe_clip returns (text, extra)."""
    from air_traffic_monitor import replay

    class T:
        def ingest(self, row):
            return row

    rec = {"id": "x", "audio": "a.wav", "ts_utc": "2026-12-01T09:00:00+00:00"}
    apply = replay.retranscribing_apply(
        T(), [rec], CFG, lambda p, c: ("call one\ncall two", {"incomplete": 0}), workers=1
    )
    assert apply(rec)["text"] == "call one\ncall two"
    apply.pool.shutdown()
    apply2 = replay.retranscribing_apply(T(), [rec], CFG, lambda p, c: "plain text", workers=1)
    assert apply2(rec)["text"] == "plain text"
    apply2.pool.shutdown()


def test_until_local_keeps_only_what_arrived_by_that_time():
    from air_traffic_monitor.replay import until_local

    def r(local, utc, dur=3.0):
        return {"ts_local": f"2026-12-01T{local}+02:00", "ts_utc": f"2026-12-01T{utc}+00:00", "duration_s": dur}

    recs = [r("11:28:00", "09:28:00"), r("11:29:50", "09:29:50"), r("11:29:59", "09:29:59"), r("11:31:00", "09:31:00")]
    kept = until_local(recs, "11:30")
    assert [x["ts_local"][11:19] for x in kept] == [
        "11:28:00",
        "11:29:50",
    ]  # arrival = end of the recording: 11:29:59 ends at 11:30:02
    assert len(until_local(recs, "11:45")) == 4 and until_local(recs, "11:00") == []


def test_simulated_time_stands_still_while_a_clip_is_analysed(tmp_path):
    """Analysing a clip (speech-to-text + LLM) takes real seconds; at 10x the roster,
    ages and fading raced ahead of the radio."""
    t = picture.Tracker(CFG, root=tmp_path)
    real = FakeReal()
    seen = []

    def slow(r):
        seen.append(rp.clock.now())
        real.t += 100  # 100 real seconds = 1000 simulated at 10x
        seen.append(rp.clock.now())

    rp = Replay(t, [message(0)], speed=10, apply=slow, sleep=real.sleep, real=real)
    rp._play_one(message(0))  # one clip, not the whole replay (run() pauses the clock at the end)
    assert seen[0] == seen[1] and not rp.clock.paused and not rp.status()["paused"]
    real.t += 1
    assert rp.clock.now() == seen[0] + timedelta(seconds=10)  # and it runs again afterwards


def test_a_pause_pressed_during_analysis_is_kept(tmp_path):
    t = picture.Tracker(CFG, root=tmp_path)
    real = FakeReal()

    def apply(r):
        rp.control("pause")
        real.t += 100

    rp = Replay(t, [message(0)], speed=10, apply=apply, sleep=real.sleep, real=real)
    rp._play_one(message(0))  # one clip, not the whole replay (run() pauses the clock at the end)
    assert rp.status()["paused"] and rp.clock.paused  # not resumed behind the user's back
    now = rp.clock.now()
    real.t += 50
    assert rp.clock.now() == now
    rp.control("toggle")  # space = play
    real.t += 1
    assert not rp.status()["paused"] and rp.clock.now() == now + timedelta(seconds=10)


def test_play_pressed_during_analysis_resumes_afterwards(tmp_path):
    t = picture.Tracker(CFG, root=tmp_path)
    real = FakeReal()

    def apply(r):
        rp.control("pause")
        rp.control("play")
        assert rp.clock.paused  # still held until the analysis ends
        real.t += 100

    rp = Replay(t, [message(0)], speed=10, apply=apply, sleep=real.sleep, real=real)
    rp._play_one(message(0))  # one clip, not the whole replay (run() pauses the clock at the end)
    assert not rp.clock.paused and not rp.status()["paused"]


def test_prepare_analyses_everything_up_front_then_plays_from_the_cache(tmp_path):
    t = picture.Tracker(CFG, root=tmp_path)
    real = FakeReal()
    recs = [message(0, "CSN"), message(1, "CWK"), message(2, "CGB")]
    calls, progress, running = [], [], []

    def analyse(r):
        calls.append(r["id"])
        progress.append(rp.status()["preparing"]["done"])
        running.append(rp.status()["running"])
        if r["id"] == recs[2]["id"]:
            raise RuntimeError("api down")  # one failed clip must not stop the replay
        return [r]  # a list of records, as picture.Tracker.ingest returns

    rp = Replay(t, recs, speed=10, sleep=real.sleep, real=real)
    rp.prepare(analyse)
    assert (
        calls == [r["id"] for r in recs] and progress == [0, 1, 2] and running == [False, False, False]
    )  # the clock is held meanwhile
    assert (
        rp.status()["preparing"] is None and not rp.clock.paused and t.snapshot()["aircraft"] == []
    )  # nothing shown yet
    assert rp.run() == 3
    assert len(calls) == 3  # played from the cache: no second analysis
    assert {a["callsign"] for a in t.snapshot()["aircraft"]} == {"CSN", "CWK"}  # the failed clip applied nothing
    assert t.snapshot()["replay"]["done"] and t.snapshot()["replay"]["preparing"] is None


def test_status_reports_whether_the_clock_runs(tmp_path):
    t = picture.Tracker(CFG, root=tmp_path)
    real = FakeReal()
    rp = Replay(t, [message(0)], speed=10, sleep=real.sleep, real=real)
    assert rp.status()["running"] is True and rp.status()["preparing"] is None
    rp.control("pause")
    assert rp.status()["running"] is False and rp.status()["paused"] is True


def test_from_local_keeps_the_records_that_start_at_or_after_that_time():
    from air_traffic_monitor.replay import from_local, until_local

    def r(local, utc):
        return {"ts_local": f"2026-12-01T{local}+02:00", "ts_utc": f"2026-12-01T{utc}+00:00", "duration_s": 3.0}

    recs = [r("11:29:58", "09:29:58"), r("11:30:00", "09:30:00"), r("11:31:10", "09:31:10"), r("11:49:00", "09:49:00")]
    assert [x["ts_local"][11:19] for x in from_local(recs, "11:30")] == [
        "11:30:00",
        "11:31:10",
        "11:49:00",
    ]  # starts at 11:30 or later
    assert [x["ts_local"][11:19] for x in until_local(from_local(recs, "11:30"), "11:40")] == ["11:30:00", "11:31:10"]
    assert from_local(recs, "12:00") == []


def test_play_on_a_running_clock_does_not_move_it_back():
    real = FakeReal()
    c = SimClock(T0, 10, real)
    c.pause()
    real.t = 5
    c.resume()
    real.t = 10
    before = c.now()
    c.resume()  # "play" pressed while already running
    assert c.now() == before == T0 + timedelta(seconds=50)


def test_controls_are_ignored_while_preparing(tmp_path):
    t = picture.Tracker(CFG, root=tmp_path)
    real = FakeReal()
    rp = Replay(t, [message(0), message(1)], speed=10, sleep=real.sleep, real=real)

    def analyse(r):
        rp.control("toggle")  # space pressed while PREPARING
        return [r]

    rp.prepare(analyse)
    assert rp.status()["paused"] is False and rp.status()["running"] is True


def test_control_rejects_bad_input_with_a_clear_message(tmp_path):
    import pytest

    rp = Replay(picture.Tracker(CFG, root=tmp_path), [message(0)], speed=10)
    with pytest.raises(ValueError, match="unknown replay action"):
        rp.control("jump")
    for bad in (None, 0, 500, "5"):
        with pytest.raises(ValueError, match="speed must be"):
            rp.control("speed", bad)


def test_select_records_explains_why_nothing_is_left(tmp_path):
    import pytest

    from air_traffic_monitor.replay import select_records

    with pytest.raises(LookupError, match="Nothing to replay"):
        select_records(CFG, root=tmp_path)
    doc = {
        "clip": "2026-11-30T060000Z",
        "ts_utc": T0.isoformat(),
        "ts_local": "2026-11-30T08:00:00+02:00",
        "duration_s": 3.0,
        "audio": "a/x.wav",
        "transmissions": [
            {"n": 1, "speaker": "aircraft", "t0_s": 0.0, "t1_s": 3.0, "messages": [{"aircraft": [], "text": "x"}]}
        ],
    }
    (tmp_path / "l").mkdir()
    (tmp_path / "l" / "2026-11-30.transcript.jsonl").write_text(json.dumps(doc) + "\n")
    assert len(select_records(CFG, root=tmp_path)) == 1
    with pytest.raises(LookupError, match="time range"):
        select_records(CFG, start="09:00", root=tmp_path)


def test_build_plays_stored_records_on_an_empty_tracker(tmp_path):
    from air_traffic_monitor.replay import build

    tracker, ctrl, play = build(CFG, [message(0)], speed=1000, idle_cap_s=1, temp_root=tmp_path)
    assert tracker.root == tmp_path / "live" and ctrl.tracker is tracker
    ctrl.run()
    assert [e["callsign"] for e in tracker.snapshot()["feed"]] == ["CSN"]


def test_load_captures_has_every_recording_in_time_order(tmp_path):
    from air_traffic_monitor import storage
    from air_traffic_monitor.replay import load_captures

    for day, hhmmss in (("2026-12-01", "091500"), ("2026-11-30", "080000"), ("2026-12-01", "090000")):
        ts = f"{day}T{hhmmss[:2]}:{hhmmss[2:4]}:{hhmmss[4:]}+00:00"
        row = {"id": f"{day}T{hhmmss}Z", "ts_utc": ts, "audio": f"a/{day}/{hhmmss}.wav"}  # never transcribed
        storage.append_jsonl(storage.day_file(CFG, day, storage.CAPTURE, tmp_path), row)
    assert [r["id"][11:17] for r in load_captures(CFG, tmp_path)] == ["080000", "090000", "091500"]
    assert [r["id"][11:17] for r in load_captures(CFG, tmp_path, day="2026-12-01")] == ["090000", "091500"]
