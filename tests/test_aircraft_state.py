import json
from datetime import datetime, timedelta, timezone

from sdr_aviation import aircraft as ac, schema
from sdr_aviation.picture import Tracker
from tests.test_picture import FakeAPI, make, xpdr_log

CWC_W = "Charlie Whiskey Charlie"
T0 = datetime(2026, 11, 30, 6, 0, 0, tzinfo=timezone.utc)


def clip(at_s, text, cid=None):
    ts = T0 + timedelta(seconds=at_s)
    return {"id": cid or ts.strftime("%Y-%m-%dT%H%M%SZ"), "ts_utc": ts.isoformat(), "ts_local": (ts + timedelta(hours=2)).isoformat(),
            "duration_s": 3.0, "audio": "a/x.wav", "text": text}


def upd(cs="CWC", state="downwind", messages=(1,), confidence="high", **kw):
    return {"callsign": cs, "state": state, "messages": list(messages), "confidence": confidence, "reason": "r",
            **{k: kw.get(k) for k in ("runway", "clearance", "altitude_ft", "position_point", "distance_nm", "circuit_side", "origin",
                                       "destination", "aircraft_type", "position_note")}}


def answer(text, updates, cs="CWC", speaker="aircraft", role="sender"):
    return {"transmissions": [{"speaker": speaker, "confidence": "high", "airport": {},
            "messages": [{"aircraft": [{"callsign": cs, "role": role, "heard": None}] if cs else [], "text": text, "reply_to": None,
                          "intent": "x", "summary_en": "s"}]}], "aircraft_updates": updates}


def feed(t, at_s, text, updates, **kw):
    return t.ingest(clip(at_s, text), FakeAPI(answer(text, updates, **kw)))


def test_a_possible_sequence_is_applied_without_flags(tmp_path):
    t, _ = make(tmp_path)
    for at, st in ((0, "downwind"), (60, "base"), (90, "final"), (120, "landing")):
        feed(t, at, f"{CWC_W} {st}", [upd(state=st, runway="28")])
    a = t.aircraft["CWC"]
    assert a["state"] == "landing" and a["state_conf"] == "high" and a["flags"] == []
    assert [x["to"] for x in a["transitions"]] == ["downwind", "base", "final", "landing"] and all(x["valid"] for x in a["transitions"])
    assert a["phase"] == "landing" and a["zone"] == "final" and a["runway"] == "28" and "lat" in a and a["on_ground"] is False


def test_an_impossible_jump_is_accepted_with_low_confidence_and_flagged(tmp_path):
    """final -> downwind 30 s later (seen in a replay): the history or the proposal is wrong, nothing silently jumps."""
    t, _ = make(tmp_path)
    feed(t, 0, f"{CWC_W} final", [upd(state="final")])
    feed(t, 30, f"{CWC_W} downwind", [upd(state="downwind", confidence="high")])
    a = t.aircraft["CWC"]
    assert a["state"] == "downwind" and a["state_conf"] == "low"                   # accepted, but the model's "high" is overridden
    assert a["flags"] and "final -> downwind" in a["flags"][0]
    last = a["transitions"][-1]
    assert last["valid"] is False and last["from"] == "final" and last["to"] == "downwind" and last["confidence"] == "low"


def test_after_a_long_silence_anything_is_possible_again(tmp_path):
    t, _ = make(tmp_path)
    feed(t, 0, f"{CWC_W} holding", [upd(state="holding")])
    feed(t, 400, f"{CWC_W} downwind", [upd(state="downwind")])                       # 400 s with no evidence: it flew meanwhile
    a = t.aircraft["CWC"]
    assert a["state"] == "downwind" and a["state_conf"] == "high" and a["flags"] == []


def test_state_age_counts_from_the_last_evidence_not_the_first(tmp_path):
    t, _ = make(tmp_path)
    feed(t, 0, f"{CWC_W} holding", [upd(state="holding")])
    feed(t, 200, f"{CWC_W} holding", [upd(state="holding")])
    feed(t, 330, f"{CWC_W} downwind", [upd(state="downwind")])                       # 130 s since the last holding: not possible
    assert t.aircraft["CWC"]["state_conf"] == "low"


def test_the_transponder_must_agree_with_the_proposed_state(tmp_path):
    t, cfg = make(tmp_path)
    t.clock = lambda: T0 + timedelta(seconds=60)
    xpdr_log(tmp_path, cfg, [{"hex": "1", "callsign": "CWC", "ga": True, "alt_ft": 2400, "msgs": 9}], ts="2026-11-30T06:00:30+00:00")
    feed(t, 40, f"{CWC_W} holding point", [upd(state="holding", confidence="high")])           # the transponder says 2400 ft airborne
    a = t.aircraft["CWC"]
    assert a["state"] == "holding" and a["state_conf"] == "low" and "transponder says airborne" in a["flags"][0]


def test_between_messages_the_transponder_moves_the_displayed_state_on(tmp_path):
    t, cfg = make(tmp_path)
    feed(t, 0, f"{CWC_W} holding point", [upd(state="holding")])
    t.clock = lambda: T0 + timedelta(seconds=100)
    xpdr_log(tmp_path, cfg, [{"hex": "1", "callsign": "CWC", "ga": True, "alt_ft": 500, "msgs": 9, "vrate": 600}], ts="2026-11-30T06:01:20+00:00")
    a = t.snapshot()["aircraft"][0]
    assert a["state"] == "holding" and a["state_inferred"] == "climbing" and a["phase"] == "climbing" and a["state_conf"] == "low"
    assert a["radio_conflict"] is True and "lat" not in a and "transponder says airborne" in a["flags"][-1]
    assert t.aircraft["CWC"]["state"] == "holding" and t.aircraft["CWC"]["state_conf"] == "high"       # the stored history is untouched


def test_consistent_radio_and_transponder_keep_state_and_position(tmp_path):
    t, cfg = make(tmp_path)
    feed(t, 0, f"{CWC_W} downwind", [upd(state="downwind")])
    t.clock = lambda: T0 + timedelta(seconds=40)
    xpdr_log(tmp_path, cfg, [{"hex": "1", "callsign": "CWC", "ga": True, "alt_ft": 800, "msgs": 9}], ts="2026-11-30T06:00:30+00:00")
    a = t.snapshot()["aircraft"][0]
    assert a["state"] == "downwind" and "state_inferred" not in a and "lat" in a and a["altitude_ft"] == 800


def test_updates_only_for_aircraft_the_clip_concerns(tmp_path):
    t, _ = make(tmp_path)
    ups = [upd("CWC", "downwind"), upd("XYZ", "final"),                     # XYZ is nobody in the clip: dropped
           upd("CWX", "base"),                                                # one letter off CWC: moved to CWC (the later one wins)
           upd("CWC", "banana" if False else "final", messages=(9,))]         # a reference beyond the messages is ignored
    recs = feed(t, 0, f"{CWC_W} on frequency", ups)
    doc = json.loads(next((tmp_path / "l").glob("*.transcript.jsonl")).read_text())
    assert [u["callsign"] for u in doc["aircraft_updates"]] == ["CWC"] and doc["aircraft_updates"][0]["state"] == "final"
    assert doc["aircraft_updates"][0]["messages"] == [] and "XYZ" not in t.aircraft
    assert t.aircraft["CWC"]["state"] == "final" and len(recs) == 1 and schema.validate(doc) == []


def test_unknown_states_are_dropped(tmp_path):
    t, _ = make(tmp_path)
    feed(t, 0, f"{CWC_W} on frequency", [{**upd("CWC", "downwind"), "state": "flying_saucer"}])
    assert "state" not in t.aircraft["CWC"]


def test_an_update_rides_on_the_last_evidence_message_and_replays_identically(tmp_path):
    t, cfg = make(tmp_path)
    text1, text2 = f"{CWC_W} cleared to land.", "Charlie Sierra November number two."
    ans = {"transmissions": [{"speaker": "tower", "confidence": "high", "airport": {}, "messages": [
              {"aircraft": [{"callsign": "CWC", "role": "addressee", "heard": None}], "text": text1, "reply_to": None, "intent": "a", "summary_en": "s"},
              {"aircraft": [{"callsign": "CSN", "role": "addressee", "heard": None}], "text": text2, "reply_to": None, "intent": "b", "summary_en": "s"}]}],
           "aircraft_updates": [upd("CSN", "downwind", messages=(2,)), upd("CWC", "final", messages=(1,), runway="28", clearance="cleared to land 28")]}
    t.ingest(clip(0, f"{text1} {text2}"), FakeAPI(ans))
    doc = json.loads(next((tmp_path / "l").glob("*.transcript.jsonl")).read_text())
    recs = schema.flat_records(doc)
    assert [u["callsign"] for u in recs[0]["updates"]] == ["CWC"] and [u["callsign"] for u in recs[1]["updates"]] == ["CSN"]
    assert t.aircraft["CWC"]["state"] == "final" and t.aircraft["CWC"]["clearance"] == "cleared to land 28" and t.aircraft["CSN"]["state"] == "downwind"
    t2 = Tracker(cfg, root=tmp_path)                                          # fresh process, replay without the LLM
    for cs in ("CWC", "CSN"):
        for k in ("state", "state_conf", "phase", "zone", "runway", "lat", "lon", "flags", "clearance"):
            assert t2.aircraft[cs].get(k) == t.aircraft[cs].get(k), (cs, k)
        assert t2.aircraft[cs]["transitions"] == t.aircraft[cs]["transitions"]


def test_a_spoken_reporting_point_beats_the_zone_of_the_state(tmp_path):
    t, _ = make(tmp_path)
    feed(t, 0, f"{CWC_W} over Bazra", [upd(state="inbound", position_point="BAZRA")])
    a = t.aircraft["CWC"]
    assert a["point"] == "BAZRA" and a["position_label"] == "Bazra" and a["zone"] == "inbound"


def test_a_state_without_a_zone_keeps_the_last_position(tmp_path):
    t, _ = make(tmp_path)
    feed(t, 0, f"{CWC_W} downwind", [upd(state="downwind")])
    where = (t.aircraft["CWC"]["lat"], t.aircraft["CWC"]["lon"])
    feed(t, 70, f"{CWC_W} level 1200", [upd(state="level", altitude_ft=1200)])        # level has no zone of its own
    a = t.aircraft["CWC"]
    assert (a["lat"], a["lon"]) == where and "zone" not in a and a["altitude_ft"] == 1200 and a["pos_ts"] == clip(0, "")["ts_utc"]


def test_uncertainty_ring_grows_with_the_time_since_evidence(tmp_path):
    t, _ = make(tmp_path)
    feed(t, 0, f"{CWC_W} downwind", [upd(state="downwind")])
    t.clock = lambda: T0 + timedelta(seconds=5)
    near = t.snapshot()["aircraft"][0]["pos_unc_m"]
    t.clock = lambda: T0 + timedelta(seconds=120)
    far = t.snapshot()["aircraft"][0]["pos_unc_m"]
    assert 0 < near < far <= 8000
    feed(t, 130, f"{CWC_W} parked", [upd(state="parked")])
    t.clock = lambda: T0 + timedelta(seconds=135)
    assert t.snapshot()["aircraft"][0]["pos_unc_m"] <= 100                        # a parked aircraft hardly moves


def test_prompt_carries_each_aircrafts_state_history_and_last_messages(tmp_path):
    t, _ = make(tmp_path)
    t.ingest(clip(0, f"{CWC_W} downwind"), FakeAPI(answer(f"{CWC_W} downwind", [upd(state="downwind")])))
    api = FakeAPI(answer(f"{CWC_W} base", [upd(state="base")]))
    t.ingest(clip(40, f"{CWC_W} base"), api)
    p = api.prompts[0]
    assert '"state": "downwind"' in p and '"state_s_ago"' in p and "downwind (" in p and f"{CWC_W} downwind" in p
    assert "STATE" in __import__("sdr_aviation.picture", fromlist=["x"]).SYSTEM and "cannot jump" in __import__("sdr_aviation.picture", fromlist=["x"]).SYSTEM


def test_old_rows_with_message_facts_still_work(tmp_path):
    t, _ = make(tmp_path)
    t.ingest(clip(0, f"{CWC_W} downwind"), FakeAPI({"callsign": "CWC", "phase": "circuit", "zone": "downwind"}))
    a = t.aircraft["CWC"]
    assert a["phase"] == "circuit" and a["zone"] == "downwind" and "state" not in a                # the legacy path, no state machine


def test_state_updates_of_documents_feed_the_checker(tmp_path):
    t, _ = make(tmp_path)
    feed(t, 0, f"{CWC_W} final", [upd(state="final")])
    feed(t, 30, f"{CWC_W} downwind", [upd(state="downwind")])
    feed(t, 90, f"{CWC_W} base", [upd(state="base")])
    docs = [json.loads(l) for l in next((tmp_path / "l").glob("*.transcript.jsonl")).read_text().splitlines()]
    bad = ac.check_updates(schema.state_updates(docs))
    assert [(b["prev"], b["new"]) for b in bad] == [("final", "downwind")]


def test_the_map_moves_an_unheard_aircraft_on_and_forgets_where_it_was(tmp_path):
    """CDK was cleared to land at 11:39:59 and stayed on final on the map for 9 minutes (2026-12-01)."""
    t, _ = make(tmp_path)
    feed(t, 0, f"{CWC_W} cleared to land", [upd(state="final", runway="28")])
    t.clock = lambda: T0 + timedelta(seconds=10)
    a = t.snapshot()["aircraft"][0]
    assert a["phase"] == "final" and "state_projected" not in a and not any("probably" in f for f in a["flags"])
    t.clock = lambda: T0 + timedelta(seconds=100)
    a = t.snapshot()["aircraft"][0]
    assert a["state_projected"] == "rollout" and a["phase"] == "rollout" and a["state_conf"] == "low" and a["on_ground"]
    assert a["zone"] == "runway" and "lat" in a and any("probably rollout" in f for f in a["flags"])
    t.clock = lambda: T0 + timedelta(seconds=600)
    assert t.snapshot()["aircraft"] == []                     # unknown, never seen by a transponder: not drawn on final, off the list
    assert t.aircraft["CWC"]["state"] == "final"                                # the stored state (the evidence) is untouched


def test_an_unheard_aircraft_the_transponder_saw_stays_listed_without_position(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [{"hex": "1", "callsign": "CWC", "ga": True, "alt_ft": 800, "msgs": 9}], ts=(T0 - timedelta(seconds=30)).isoformat())
    feed(t, 0, f"{CWC_W} level", [upd(state="level")])
    t.clock = lambda: T0 + timedelta(seconds=600)
    a = t.snapshot()["aircraft"][0]
    assert a["callsign"] == "CWC" and a["phase"] == "unknown" and "lat" not in a       # in "on frequency, no position"


def test_the_prompt_says_where_an_unheard_aircraft_probably_is(tmp_path):
    t, _ = make(tmp_path)
    feed(t, 0, f"{CWC_W} downwind", [upd(state="downwind")])
    api = FakeAPI(answer(f"{CWC_W} final", [upd(state="final")]))
    t.ingest(clip(170, f"{CWC_W} final"), api)
    assert '"probably_now": "final"' in api.prompts[0]                         # downwind 170 s ago: base (120) then final (45)


def test_a_vague_repeat_of_the_same_state_does_not_reset_its_age(tmp_path):
    t, _ = make(tmp_path)
    feed(t, 0, f"{CWC_W} final", [upd(state="final")])
    feed(t, 100, f"{CWC_W} garbled", [upd(state="final", confidence="low")])       # "already on final" from habit, not from words
    assert t.aircraft["CWC"]["state_ts"] == clip(0, "")["ts_utc"]
    t.clock = lambda: T0 + timedelta(seconds=110)
    assert t.snapshot()["aircraft"][0]["phase"] == "rollout"
    feed(t, 120, f"{CWC_W} short final", [upd(state="final", confidence="high")])   # said again clearly: fresh evidence
    assert t.aircraft["CWC"]["state_ts"] == clip(120, "")["ts_utc"]


def test_a_transponder_sighting_older_than_the_call_does_not_override_it(tmp_path):
    """CDK at 500 ft seen 10 s BEFORE 'cleared to land': later the map must not call it 'level' from that old sighting."""
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [{"hex": "1", "callsign": "CWC", "ga": True, "alt_ft": 500, "msgs": 9}], ts=(T0 - timedelta(seconds=10)).isoformat())
    feed(t, 0, f"{CWC_W} cleared to land", [upd(state="final")])
    t.clock = lambda: T0 + timedelta(seconds=100)
    a = t.snapshot()["aircraft"][0]
    assert a["phase"] == "rollout" and "radio_conflict" not in a


def test_heard_once_without_transponder_is_listed_not_drawn_and_fades(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [{"hex": "2", "callsign": "CSN", "ga": True, "alt_ft": 100, "msgs": 7}],
             ts=(T0 - timedelta(seconds=30)).isoformat())                    # bursts run, never saw CWC
    feed(t, 0, f"{CWC_W} downwind", [upd(state="downwind")])
    a = next(a for a in t.snapshot()["aircraft"] if a["callsign"] == "CWC")
    assert "lat" not in a and a["state_conf"] == "low"                       # maybe a mis-hearing: listed, not on the map
    feed(t, 20, f"{CWC_W} downwind", [upd(state="downwind")])
    assert "lat" in next(a for a in t.snapshot()["aircraft"] if a["callsign"] == "CWC")      # heard twice: drawn
    feed(t, 40, f"{CWC_W} level", [upd(state="level")])
    t.clock = lambda: T0 + timedelta(seconds=40 + 310)
    assert "CWC" not in [a["callsign"] for a in t.snapshot()["aircraft"]]    # unknown, never seen, 5 min silent: off the list
