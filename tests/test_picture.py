import json
from types import SimpleNamespace

from sdr_aviation import config
from sdr_aviation.picture import Tracker, norm_callsign

CFG = config.load()
BASE = {"speaker": "aircraft", "callsign": None, "reply_to": None, "intent": "x", "summary_en": "s", "phase": None,
        "zone": None, "position_point": None, "runway": None, "circuit_side": None, "distance_nm": None,
        "altitude_ft": None, "origin": None, "destination": None, "aircraft_type": None, "position_note": None,
        "runway_in_use": None, "wind": None, "qnh": None, "airport_ops": None, "confidence": "high"}


class FakeAPI:
    """Returns queued extractions and records the prompts it was given."""
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.prompts.append(kw["messages"][1]["content"])
        msg = SimpleNamespace(content=json.dumps(BASE | self.answers.pop(0)))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=SimpleNamespace(total_tokens=1))


def row(n, text):
    return {"id": f"2026-11-30T08{n:02d}00Z", "ts_utc": f"2026-11-30T06:{n:02d}:00+00:00",
            "ts_local": f"2026-11-30T08:{n:02d}:00+02:00", "duration_s": 3.0, "audio": f"a/{n}.wav", "text": text}


def make(tmp_path):
    cfg = CFG | {"storage": {"audio_dir": "a", "log_dir": "l"}}
    return Tracker(cfg, root=tmp_path), cfg


def test_norm_callsign():
    assert norm_callsign("4X-CSN") == "CSN" and norm_callsign("csn") == "CSN" and norm_callsign(None) is None


def test_memory_links_calls_and_prompt_carries_state(tmp_path):
    t, _ = make(tmp_path)
    api = FakeAPI(
        {"callsign": "CSN", "intent": "inbound", "phase": "inbound", "position_point": "SFAIM", "altitude_ft": 1200},
        {"speaker": "tower", "callsign": "CSN", "intent": "cleared to land", "runway_in_use": "28", "runway": "28", "wind": "270/08"},
        {"callsign": "CSN", "intent": "downwind", "phase": "circuit", "zone": "downwind"})
    t.ingest(row(1, "צ'רלי סיירה נובמבר שפיים"), api)
    t.ingest(row(2, "סיירה נובמבר נחיתה 28"), api)
    t.ingest(row(3, "דאונווינד"), api)
    assert '"callsign": "CSN"' in api.prompts[1] and "שפיים" in api.prompts[1]   # state + recent tx are in context
    s = t.snapshot()
    assert s["airport"]["runway_in_use"] == "28" and s["airport"]["wind"] == "270/08"
    ac = s["aircraft"][0]
    assert ac["callsign"] == "CSN" and ac["zone"] == "downwind" and len(ac["history"]) == 3
    assert abs(ac["lat"] - 32.18) < 0.05 and ac["lat"] > 32.185      # downwind is north of the field
    assert [f["speaker"] for f in s["feed"]] == ["aircraft", "tower", "aircraft"]


def test_state_is_rebuilt_from_log(tmp_path):
    t, cfg = make(tmp_path)
    t.ingest(row(1, "אלפא ברבו צ'רלי"), FakeAPI({"callsign": "ABC", "position_point": "ARENA", "phase": "inbound"}))
    t2 = Tracker(cfg, root=tmp_path)                        # fresh process, no LLM
    ac = t2.snapshot()["aircraft"][0]
    assert ac["callsign"] == "ABC" and ac["position_label"] == "Arena" and len(t2.snapshot()["feed"]) == 1


def test_ground_aircraft_drops_stale_altitude(tmp_path):
    t, _ = make(tmp_path)
    api = FakeAPI({"callsign": "XYZ", "phase": "inbound", "altitude_ft": 2000},
                  {"callsign": "XYZ", "phase": "taxiing", "zone": "taxiway"})
    t.ingest(row(1, "אקסריי יאנקי זולו"), api)
    t.ingest(row(2, "אקסריי יאנקי זולו הסעה"), api)
    ac = t.snapshot()["aircraft"][0]
    assert ac["on_ground"] and "altitude_ft" not in ac


def test_general_call_creates_no_aircraft_and_ops_are_recorded(tmp_path):
    t, _ = make(tmp_path)
    t.ingest(row(1, "traffic"), FakeAPI({"speaker": "tower", "airport_ops": "sweeper on runway 28"}))
    s = t.snapshot()
    assert s["aircraft"] == [] and s["airport"]["ops"][0]["text"] == "sweeper on runway 28"


def test_low_confidence_is_shown_but_changes_nothing(tmp_path):
    t, _ = make(tmp_path)
    t.ingest(row(1, "x"), FakeAPI({"callsign": "ABC", "phase": "inbound", "runway_in_use": "28", "confidence": "low"}))
    s = t.snapshot()
    assert s["aircraft"] == [] and s["airport"]["runway_in_use"] is None and len(s["feed"]) == 1


def test_blank_callsign_is_filled_from_a_clear_spelled_callsign(tmp_path):
    t, _ = make(tmp_path)
    t.ingest(row(1, "צ'רלי וויסקי קילו עם הרוח"), FakeAPI({"callsign": None, "phase": "circuit"}))
    assert t.snapshot()["aircraft"][0]["callsign"] == "CWK"


def test_blank_position_point_is_filled_from_an_unambiguous_spelled_point(tmp_path):
    t, _ = make(tmp_path)
    api = FakeAPI({"callsign": "CWK", "phase": "inbound", "position_point": None})
    t.ingest(row(1, "צ'רלי וויסקי קילו מעל בצרה"), api)
    assert t.snapshot()["aircraft"][0]["position_label"] == "Bazra"
    assert "reporting points mentioned): BAZRA" in api.prompts[0]


def test_uncertain_mishearing_is_only_a_hint(tmp_path):
    t, _ = make(tmp_path)
    api = FakeAPI({"callsign": "CYS", "phase": "inbound", "position_point": None})
    t.ingest(row(1, "צ'רלי יאנקי סיירה בצהריים"), api)
    assert "uncertain" in api.prompts[0] and t.snapshot()["aircraft"][0].get("position_label") is None


def test_standard_altitude_fills_a_blank_altitude_and_reaches_the_prompt(tmp_path):
    t, _ = make(tmp_path)
    api = FakeAPI({"callsign": "CWK", "phase": "airborne", "altitude_ft": None})
    t.ingest(row(1, "צ'רלי וויסקי קילו שומר גובה אלף מאתיים"), api)
    assert t.snapshot()["aircraft"][0]["altitude_ft"] == 1200
    assert "standard altitudes mentioned, in feet): 1200" in api.prompts[0]


# ---- transponder traffic ------------------------------------------------------------------
def xpdr_log(tmp_path, cfg, aircraft, ts="2026-11-30T06:00:30+00:00"):
    from sdr_aviation import transponder
    transponder.log_burst({"ts": ts, "aircraft": aircraft}, cfg, tmp_path)


CWC = {"hex": "7394e3", "callsign": "CWC", "type": "C152", "ga": True, "alt_ft": 650, "msgs": 9, "vrate": 500}
CSN = {"hex": "7394f4", "callsign": "CSN", "type": "C152", "ga": True, "alt_ft": 100, "msgs": 7}


def test_traffic_is_in_the_prompt_and_a_close_callsign_snaps_to_it(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC, CSN])
    api = FakeAPI({"callsign": "CWC", "intent": "downwind", "phase": "circuit", "zone": "downwind"})
    rec = t.ingest(row(1, "צ'רלי וויסקי קילו עם הרוח"), api)          # heard CWK: one letter off the transponder's CWC
    p = api.prompts[0]                                              # the roster IS the active-aircraft list
    assert '"callsign": "CWC"' in p and '"status": "airborne"' in p and '"trend": "climbing"' in p and "transponder_s_ago" in p
    assert "CWC (known; start of call)" in p or "close to known (heard CWK)" in p
    assert rec["callsign"] == "CWC" and rec["xpdr"]["alt_ft"] == 650 and rec["xpdr"]["trend"] == "climbing"
    ac = t.snapshot()["aircraft"][0]
    assert ac["callsign"] == "CWC" and ac["altitude_ft"] == 650 and ac["xpdr"]["alt_ft"] == 650     # measured altitude fills the gap
    assert [a["callsign"] for a in t.snapshot()["traffic"]] == []                                   # traffic_at(now) is empty: the log is old


def test_llm_cannot_snap_to_a_transponder_callsign_the_words_do_not_support(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC])
    api = FakeAPI({"callsign": "CWC", "intent": "inbound"})          # LLM picks the aircraft that is around ...
    rec = t.ingest(row(1, "צ'רלי סיירה נובמבר שפיים"), api)           # ... but the pilot clearly said CSN
    assert rec["callsign"] == "CSN" and "xpdr" not in rec


def test_unlisted_callsign_is_kept_in_the_feed_but_not_in_the_picture(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC])                                    # a recent burst: the roster is the baseline
    api = FakeAPI({"callsign": "CSN", "intent": "request taxi", "phase": "taxiing", "runway_in_use": "28", "wind": "280/10"})
    rec = t.ingest(row(1, "צ'רלי סיירה נובמבר מונית"), api)
    assert rec["callsign"] == "CSN" and rec["unlisted"] is True and "xpdr" not in rec          # the callsign is still read correctly
    s = t.snapshot()
    assert [a["callsign"] for a in s["aircraft"]] == []               # no strip, no marker for a callsign nobody transponds
    assert s["feed"][-1]["unlisted"] is True and s["feed"][-1]["callsign"] == "CSN"
    assert s["airport"]["runway_in_use"] == "28" and s["airport"]["wind"] == "280/10"          # tower information still counts
    assert "CSN" not in t.aircraft


def test_roster_is_the_aircraft_list_with_the_radio_merged_in(tmp_path):
    from datetime import datetime, timezone
    t, cfg = make(tmp_path)
    t.clock = lambda: datetime(2026, 11, 30, 6, 1, 0, tzinfo=timezone.utc)
    xpdr_log(tmp_path, cfg, [CWC, CSN, {"hex": "7394f9", "callsign": "CGR", "ga": True, "alt_ft": 500, "msgs": 3}])
    t.ingest(row(1, "צ'רלי וויסקי צ'רלי עם הרוח"), FakeAPI({"callsign": "CWC", "zone": "downwind", "phase": "circuit"}))
    s = t.snapshot()
    by = {a["callsign"]: a for a in s["aircraft"]}
    assert s["baseline"] is True and set(by) == {"CWC", "CSN", "CGR"}                   # silent aircraft are on the list too
    assert by["CWC"]["heard_radio"] and by["CWC"]["zone"] == "downwind" and by["CWC"]["on_ground"] is False
    assert by["CWC"]["altitude_ft"] == 650 and by["CWC"]["xpdr"]["trend"] == "climbing" and "lat" in by["CWC"]   # radio gave the position
    assert by["CSN"]["heard_radio"] is False and by["CSN"]["on_ground"] is True and "lat" not in by["CSN"]       # 100 ft level: on the ground
    assert by["CGR"]["on_ground"] is False and by["CGR"]["altitude_ft"] == 500


def test_aircraft_that_left_the_roster_disappear_even_if_heard_on_the_radio(tmp_path):
    from datetime import datetime, timezone
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC])
    t.ingest(row(1, "צ'רלי וויסקי צ'רלי עם הרוח"), FakeAPI({"callsign": "CWC", "zone": "downwind"}))
    t.clock = lambda: datetime(2026, 11, 30, 6, 2, 0, tzinfo=timezone.utc)
    assert [a["callsign"] for a in t.snapshot()["aircraft"]] == ["CWC"]
    xpdr_log(tmp_path, cfg, [], ts="2026-11-30T06:09:30+00:00")        # later bursts hear nobody: CWC left (landed, transponder off)
    t.clock = lambda: datetime(2026, 11, 30, 6, 10, 0, tzinfo=timezone.utc)
    s = t.snapshot()
    assert s["baseline"] is True and s["aircraft"] == []
    assert "CWC" in t.aircraft                                          # the radio history is kept, just not shown


def test_without_a_recent_burst_the_picture_is_radio_only(tmp_path):
    t, cfg = make(tmp_path)                                             # no transponder log at all
    rec = t.ingest(row(1, "צ'רלי סיירה נובמבר מונית"), FakeAPI({"callsign": "CSN", "phase": "taxiing"}))
    assert "unlisted" not in rec and [a["callsign"] for a in t.snapshot()["aircraft"]] == ["CSN"] and t.snapshot()["baseline"] is False


def test_roster_only_can_be_switched_off(tmp_path):
    t, cfg = make(tmp_path)
    cfg = cfg | {"transponder": dict(cfg["transponder"], roster_only=False)}
    t.cfg = cfg
    xpdr_log(tmp_path, cfg, [CWC])
    rec = t.ingest(row(1, "צ'רלי סיירה נובמבר מונית"), FakeAPI({"callsign": "CSN", "phase": "taxiing"}))
    assert "unlisted" not in rec and "CSN" in {a["callsign"] for a in t.snapshot()["aircraft"]}


def test_unlisted_records_replay_as_unlisted(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC])
    t.ingest(row(1, "צ'רלי סיירה נובמבר מונית"), FakeAPI({"callsign": "CSN", "phase": "taxiing"}))
    t2 = Tracker(cfg, root=tmp_path)                                    # fresh process, replays *.picture.jsonl
    assert "CSN" not in t2.aircraft and t2.feed[-1]["unlisted"] is True


def test_transponder_facts_in_apply(tmp_path):
    t, _ = make(tmp_path)
    base = row(1, "x") | BASE
    # an LLM that says "taxiing" for an aircraft the transponder reports at 900 ft: the measured altitude wins
    t._apply(base | {"callsign": "CWC", "phase": "taxiing", "zone": "taxiway", "xpdr": {"alt_ft": 900, "trend": "level"}})
    ac = t.aircraft["CWC"]
    assert ac["on_ground"] is False and ac["altitude_ft"] == 900 and ac["xpdr"]["trend"] == "level"
    # transponder ground flag: on the ground, stale altitude dropped
    t._apply(row(2, "y") | BASE | {"callsign": "CWC", "xpdr": {"on_ground": True}})
    assert t.aircraft["CWC"]["on_ground"] is True and "altitude_ft" not in t.aircraft["CWC"]
    # a spoken altitude is kept; ADS-B position replaces the guessed one
    t._apply(row(3, "z") | BASE | {"callsign": "CSN", "altitude_ft": 1200, "zone": "downwind",
                                    "xpdr": {"alt_ft": 1150, "lat": 32.2, "lon": 34.85}})
    ac = t.aircraft["CSN"]
    assert ac["altitude_ft"] == 1200 and ac["xpdr"]["alt_ft"] == 1150
    assert (ac["lat"], ac["lon"], ac["pos_src"]) == (32.2, 34.85, "adsb")


def test_replay_of_picture_log_keeps_transponder_facts(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC])
    t.ingest(row(1, "צ'רלי וויסקי צ'רלי עם הרוח"), FakeAPI({"callsign": "CWC", "zone": "downwind"}))
    t2 = Tracker(cfg, root=tmp_path)                 # fresh process, replays *.picture.jsonl, no LLM
    assert t2.aircraft["CWC"]["xpdr"]["alt_ft"] == 650


def test_correction_context_merges_traffic_callsigns(tmp_path):
    from datetime import datetime, timezone
    t, cfg = make(tmp_path)
    t.clock = lambda: datetime(2026, 11, 30, 6, 1, 0, tzinfo=timezone.utc)
    xpdr_log(tmp_path, cfg, [CWC, CSN])
    ctx = t.correction_context()
    assert ctx["known"] == ["CWC", "CSN"] and ctx["traffic_callsigns"] == ["CWC", "CSN"] and len(ctx["traffic"]) == 2


def test_replay_tracker_reads_the_real_transponder_log(tmp_path):
    cfg = CFG | {"storage": {"audio_dir": "a", "log_dir": "l"}}
    real, tmp = tmp_path / "real", tmp_path / "replay"
    xpdr_log(real, cfg, [CWC])
    t = Tracker(cfg, root=tmp, xpdr_root=real)
    api = FakeAPI({"callsign": "CWC"})
    t.ingest(row(1, "צ'רלי וויסקי קילו"), api)
    assert '"callsign": "CWC"' in api.prompts[0] and '"type": "C152"' in api.prompts[0]
