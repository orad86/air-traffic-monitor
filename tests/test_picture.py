from datetime import UTC, datetime

from air_traffic_monitor import resolve
from air_traffic_monitor.phonetic import norm_callsign
from air_traffic_monitor.picture import Tracker
from tests.fakes import FakeChat, follow_feed, ingest1, make, row, xpdr_log


def test_norm_callsign():
    assert norm_callsign("4X-CSN") == "CSN" and norm_callsign("csn") == "CSN" and norm_callsign(None) is None


def test_memory_links_calls_and_prompt_carries_state(tmp_path):
    t, _ = make(tmp_path)
    api = FakeChat(
        {"callsign": "CSN", "intent": "inbound", "state": "inbound", "position_point": "SFAIM", "altitude_ft": 1200},
        {
            "speaker": "tower",
            "callsign": "CSN",
            "intent": "cleared to land",
            "runway_in_use": "28",
            "runway": "28",
            "wind": "270/08",
        },
        {"callsign": "CSN", "intent": "downwind", "state": "downwind"},
    )
    t.ingest(row(1, "צ'רלי סיירה נובמבר שפיים"), api)
    t.ingest(row(2, "סיירה נובמבר נחיתה 28"), api)
    t.ingest(row(3, "דאונווינד"), api)
    assert '"callsign": "CSN"' in api.prompts[1] and "שפיים" in api.prompts[1]  # state + recent tx are in context
    s = t.snapshot()
    assert s["airport"]["runway_in_use"] == "28" and s["airport"]["wind"] == "270/08"
    ac = s["aircraft"][0]
    assert ac["callsign"] == "CSN" and ac["zone"] == "downwind" and len(ac["history"]) == 3
    assert abs(ac["lat"] - 32.18) < 0.05 and ac["lat"] > 32.185  # downwind is north of the field
    assert [f["speaker"] for f in s["feed"]] == ["aircraft", "tower", "aircraft"]


def test_state_is_rebuilt_from_log(tmp_path):
    t, cfg = make(tmp_path)
    t.ingest(row(1, "אלפא ברבו צ'רלי"), FakeChat({"callsign": "ABC", "position_point": "ARENA", "state": "inbound"}))
    t2 = follow_feed(Tracker(cfg, root=tmp_path))  # fresh process, no LLM
    ac = t2.snapshot()["aircraft"][0]
    assert ac["callsign"] == "ABC" and ac["position_label"] == "Arena" and len(t2.snapshot()["feed"]) == 1


def test_ground_aircraft_drops_stale_altitude(tmp_path):
    t, _ = make(tmp_path)
    api = FakeChat(
        {"callsign": "CYZ", "state": "inbound", "altitude_ft": 2000},
        {"callsign": "CYZ", "state": "taxiing"},
    )
    t.ingest(row(1, "צ'רלי יאנקי זולו"), api)
    t.ingest(row(2, "צ'רלי יאנקי זולו הסעה"), api)
    ac = t.snapshot()["aircraft"][0]
    assert ac["on_ground"] and "altitude_ft" not in ac


def test_general_call_creates_no_aircraft_and_ops_are_recorded(tmp_path):
    t, _ = make(tmp_path)
    t.ingest(row(1, "traffic"), FakeChat({"speaker": "tower", "airport_ops": "sweeper on runway 28"}))
    s = t.snapshot()
    assert s["aircraft"] == [] and s["airport"]["ops"][0]["text"] == "sweeper on runway 28"


def test_low_confidence_is_shown_but_changes_nothing(tmp_path):
    t, _ = make(tmp_path)
    t.ingest(row(1, "x"), FakeChat({"callsign": "ABC", "state": "inbound", "runway_in_use": "28", "confidence": "low"}))
    s = t.snapshot()
    assert s["aircraft"] == [] and s["airport"]["runway_in_use"] is None and len(s["feed"]) == 1


def test_blank_callsign_is_filled_from_a_clear_spelled_callsign(tmp_path):
    t, _ = make(tmp_path)
    t.ingest(row(1, "צ'רלי וויסקי קילו עם הרוח"), FakeChat({"callsign": None, "state": "downwind"}))
    assert t.snapshot()["aircraft"][0]["callsign"] == "CWK"


def test_blank_position_point_is_filled_from_an_unambiguous_spelled_point(tmp_path):
    t, _ = make(tmp_path)
    api = FakeChat({"callsign": "CWK", "state": "inbound", "position_point": None})
    t.ingest(row(1, "צ'רלי וויסקי קילו מעל בצרה"), api)
    assert t.snapshot()["aircraft"][0]["position_label"] == "Bazra"
    assert "reporting points mentioned): BAZRA" in api.prompts[0]


def test_uncertain_mishearing_is_only_a_hint(tmp_path):
    t, _ = make(tmp_path)
    api = FakeChat({"callsign": "CYS", "state": "inbound", "position_point": None})
    t.ingest(row(1, "צ'רלי יאנקי סיירה בצהריים"), api)
    assert "uncertain" in api.prompts[0] and t.snapshot()["aircraft"][0].get("position_label") is None


def test_standard_altitude_fills_a_blank_altitude_and_reaches_the_prompt(tmp_path):
    t, _ = make(tmp_path)
    api = FakeChat({"callsign": "CWK", "state": "inbound", "altitude_ft": None})
    t.ingest(row(1, "צ'רלי וויסקי קילו שומר גובה אלף מאתיים"), api)
    assert t.snapshot()["aircraft"][0]["altitude_ft"] == 1200
    assert "standard altitudes mentioned, in feet): 1200" in api.prompts[0]


# ---- transponder traffic ------------------------------------------------------------------
CWC = {"hex": "7394e3", "callsign": "CWC", "type": "C152", "ga": True, "alt_ft": 650, "msgs": 9, "vrate": 500}
CSN = {"hex": "7394f4", "callsign": "CSN", "type": "C152", "ga": True, "alt_ft": 100, "msgs": 7}


def test_traffic_is_in_the_prompt_and_a_garbled_callsign_snaps_to_it(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC, CSN])
    api = FakeChat({"callsign": "CWC", "intent": "downwind", "state": "downwind"})
    rec = ingest1(
        t, row(1, "יאנקי וויסקי צ'רלי עם הרוח"), api
    )  # "YWC": no local callsign starts with Y, one letter off CWC
    p = api.prompts[0]
    assert (
        '"callsign": "CWC"' in p
        and '"status": "airborne"' in p
        and '"trend": "climbing"' in p
        and "transponder_s_ago" in p
    )
    assert rec["callsign"] == "CWC" and rec["xpdr"]["alt_ft"] == 650 and rec["xpdr"]["trend"] == "climbing"
    assert rec["aircraft"][0]["match"] == "snapped" and rec["aircraft"][0]["confirmed"] is True
    ac = next(a for a in t.snapshot()["aircraft"] if a["callsign"] == "CWC")
    assert ac["altitude_ft"] == 650 and ac["xpdr"]["alt_ft"] == 650  # measured altitude fills the gap
    assert [a["callsign"] for a in t.snapshot()["traffic"]] == ["CWC", "CSN"]


def test_clearly_spelled_callsign_beats_the_model_and_the_roster(tmp_path):
    # the pilot clearly says CWK; the transponder only saw CWC (one letter away) and the model picks it: the words win
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC])
    rec = ingest1(t, row(1, "צ'רלי וויסקי קילו עם הרוח"), FakeChat({"callsign": "CWC", "state": "downwind"}))
    assert rec["callsign"] == "CWK" and rec["aircraft"][0]["confirmed"] is False and "xpdr" not in rec
    by = {a["callsign"]: a for a in t.snapshot()["aircraft"]}
    assert set(by) == {"CWK", "CWC"} and by["CWK"]["heard_radio"] and not by["CWC"]["heard_radio"]


def test_llm_cannot_pick_a_transponder_callsign_the_words_do_not_support(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC])
    api = FakeChat({"callsign": "CWC", "intent": "inbound"})  # LLM picks the aircraft that is around ...
    rec = ingest1(t, row(1, "צ'רלי סיירה נובמבר שפיים"), api)  # ... but the pilot clearly said CSN
    assert rec["callsign"] == "CSN" and "xpdr" not in rec and rec["aircraft"][0]["confirmed"] is False


def test_clean_callsign_off_the_roster_is_a_new_aircraft_not_a_mishearing(tmp_path):
    # the bursts only sample the traffic: DBA can talk minutes before a burst sees it
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC, CSN])
    api = FakeChat(
        {"callsign": "DBA", "intent": "request taxi", "state": "taxiing", "runway_in_use": "28", "wind": "280/10"}
    )
    rec = ingest1(t, row(1, "דלתא ברבו אלפא מונית"), api)
    assert (
        rec["callsign"] == "DBA" and rec["aircraft"][0]["match"] == "exact" and rec["aircraft"][0]["confirmed"] is False
    )
    s = t.snapshot()
    by = {a["callsign"]: a for a in s["aircraft"]}
    assert set(by) == {"CWC", "CSN", "DBA"} and by["DBA"]["heard_radio"] and by["DBA"]["confirmed"] is False
    assert (
        by["DBA"]["state_conf"] == "low" and "heard once, no transponder seen" in by["DBA"]["flags"]
    )  # maybe a mis-hearing
    assert by["CWC"]["confirmed"] and not by["CWC"]["heard_radio"]
    assert s["airport"]["runway_in_use"] == "28" and s["airport"]["wind"] == "280/10"


def test_garbled_callsign_nobody_is_close_to_is_dropped(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC, CSN])
    rec = ingest1(
        t,
        row(1, "יאנקי ברבו אלפא מונית"),
        FakeChat({"callsign": "YBA", "intent": "request taxi", "runway_in_use": "28"}),
    )
    assert rec["callsign"] is None and rec["aircraft"][0]["heard"] == "YBA" and rec["aircraft"][0]["match"] == "none"
    assert "YBA" not in t.aircraft and t.snapshot()["airport"]["runway_in_use"] == "28"


def test_ambiguous_short_form_is_dropped_not_guessed(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(
        tmp_path,
        cfg,
        [
            {"hex": "1", "callsign": "CWK", "ga": True, "alt_ft": 500, "msgs": 7},
            {"hex": "2", "callsign": "DWK", "ga": True, "alt_ft": 700, "msgs": 7},
        ],
    )
    rec = ingest1(t, row(1, "וויסקי קילו עם הרוח"), FakeChat({"callsign": "WK"}))  # last two letters of CWK and of DWK
    assert rec["callsign"] is None and rec["aircraft"][0]["match"] == "none"


def test_roster_is_the_aircraft_list_with_the_radio_merged_in(tmp_path):
    from datetime import datetime

    t, cfg = make(tmp_path)
    t.clock = lambda: datetime(2026, 11, 30, 6, 1, 0, tzinfo=UTC)
    xpdr_log(tmp_path, cfg, [CWC, CSN, {"hex": "7394f9", "callsign": "CGR", "ga": True, "alt_ft": 500, "msgs": 3}])
    t.ingest(row(1, "צ'רלי וויסקי צ'רלי עם הרוח"), FakeChat({"callsign": "CWC", "state": "downwind"}))
    s = t.snapshot()
    by = {a["callsign"]: a for a in s["aircraft"]}
    assert s["baseline"] is True and set(by) == {"CWC", "CSN", "CGR"}  # silent aircraft are on the list too
    assert by["CWC"]["heard_radio"] and by["CWC"]["zone"] == "downwind" and by["CWC"]["on_ground"] is False
    assert (
        by["CWC"]["altitude_ft"] == 650 and by["CWC"]["xpdr"]["trend"] == "climbing" and "lat" in by["CWC"]
    )  # radio gave the position
    assert (
        by["CSN"]["heard_radio"] is False and by["CSN"]["on_ground"] is True and "lat" not in by["CSN"]
    )  # 100 ft level: on the ground
    assert by["CGR"]["on_ground"] is False and by["CGR"]["altitude_ft"] == 500


def test_aircraft_fade_out_after_window_without_evidence(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC])
    t.ingest(row(1, "צ'רלי וויסקי צ'רלי עם הרוח"), FakeChat({"callsign": "CWC", "state": "downwind"}))
    t.clock = lambda: datetime(2026, 11, 30, 6, 10, 0, tzinfo=UTC)
    assert [a["callsign"] for a in t.snapshot()["aircraft"]] == ["CWC"]  # 9 minutes: still on the list
    t.clock = lambda: datetime(2026, 11, 30, 6, 20, 0, tzinfo=UTC)
    assert t.snapshot()["aircraft"] == [] and "CWC" in t.aircraft  # nothing for > window_s: gone, history kept


def test_without_a_recent_burst_the_picture_is_radio_only(tmp_path):
    t, cfg = make(tmp_path)  # no transponder log at all
    rec = ingest1(t, row(1, "צ'רלי סיירה נובמבר מונית"), FakeChat({"callsign": "CSN", "state": "taxiing"}))
    assert rec["callsign"] == "CSN" and rec["aircraft"][0]["match"] == "exact"
    assert [a["callsign"] for a in t.snapshot()["aircraft"]] == ["CSN"] and t.snapshot()["baseline"] is False


def test_snapped_callsign_replays_the_same(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC, CSN])
    t.ingest(row(1, "יאנקי וויסקי צ'רלי עם הרוח"), FakeChat({"callsign": "YWC", "state": "downwind"}))
    t2 = Tracker(cfg, root=tmp_path)  # fresh process, replays the transcript log, no LLM
    assert "CWC" in t2.aircraft and "YWC" not in t2.aircraft


def test_lone_charlie_is_not_expanded_to_a_known_aircraft(tmp_path):
    t, _ = make(tmp_path)
    text = "צ'רלי, מותר לנחות מסלול 28"
    out = resolve.resolve_aircraft({"callsign": "CXY", "role": "addressee"}, text, {"CWC": 2}, {}, [])
    assert out["callsign"] is None and out["match"] == "none"
