import json
import re
from datetime import UTC, datetime
from types import SimpleNamespace

from sdr_aviation import config
from sdr_aviation.picture import Tracker, norm_callsign

CFG = config.load()
BASE = {
    "speaker": "aircraft",
    "callsign": None,
    "reply_to": None,
    "intent": "x",
    "summary_en": "s",
    "phase": None,
    "zone": None,
    "position_point": None,
    "runway": None,
    "circuit_side": None,
    "distance_nm": None,
    "altitude_ft": None,
    "origin": None,
    "destination": None,
    "aircraft_type": None,
    "position_note": None,
    "runway_in_use": None,
    "wind": None,
    "qnh": None,
    "airport_ops": None,
    "confidence": "high",
}


MESSAGE_FACTS = (
    "reply_to",
    "intent",
    "summary_en",
    "phase",
    "zone",
    "position_point",
    "runway",
    "circuit_side",
    "distance_nm",
    "altitude_ft",
    "origin",
    "destination",
    "aircraft_type",
    "position_note",
)


class FakeAPI:
    """Returns queued answers and records the prompts it was given. An answer is either a full clip structure
    ({"transmissions": [...]}) or, as in the old one-record-per-clip tests, the flat fields of ONE message: the fake wraps
    those around all the pieces of the clip it is given (one transmission, one message)."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        prompt = kw["messages"][1]["content"]
        self.prompts.append(prompt)
        ans = self.answers.pop(0)
        if "transmissions" in ans:
            out = ans
        else:
            a = BASE | ans
            pieces = re.findall(r"^\[p\d+[^\]]*\] (.*)$", prompt, re.M)
            who = (
                [
                    {
                        "callsign": a["callsign"],
                        "role": "addressee" if a["speaker"] == "tower" else "sender",
                        "heard": None,
                    }
                ]
                if a["callsign"]
                else []
            )
            out = {
                "transmissions": [
                    {
                        "speaker": a["speaker"],
                        "confidence": a["confidence"],
                        "airport": {k: a[k] for k in ("runway_in_use", "wind", "qnh", "airport_ops")},
                        "messages": [{"aircraft": who, "text": " ".join(pieces)} | {k: a[k] for k in MESSAGE_FACTS}],
                    }
                ]
            }
        msg = SimpleNamespace(content=json.dumps(out))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=SimpleNamespace(total_tokens=1))


def ingest1(t, *a):
    """Ingest a one-message clip and return its record."""
    return t.ingest(*a)[0]


def row(n, text):
    return {
        "id": f"2026-11-30T08{n:02d}00Z",
        "ts_utc": f"2026-11-30T06:{n:02d}:00+00:00",
        "ts_local": f"2026-11-30T08:{n:02d}:00+02:00",
        "duration_s": 3.0,
        "audio": f"a/{n}.wav",
        "text": text,
    }


def follow_feed(t):
    """Like a live dashboard right after the newest call: the clock is the time of the last message."""
    t.clock = lambda: (
        datetime.fromisoformat(t.feed[-1]["ts_utc"]) if t.feed else datetime(2026, 11, 30, 6, 0, tzinfo=UTC)
    )
    return t


def make(tmp_path):
    cfg = CFG | {"storage": {"audio_dir": "a", "log_dir": "l"}}
    return follow_feed(Tracker(cfg, root=tmp_path)), cfg


def test_norm_callsign():
    assert norm_callsign("4X-CSN") == "CSN" and norm_callsign("csn") == "CSN" and norm_callsign(None) is None


def test_memory_links_calls_and_prompt_carries_state(tmp_path):
    t, _ = make(tmp_path)
    api = FakeAPI(
        {"callsign": "CSN", "intent": "inbound", "phase": "inbound", "position_point": "SFAIM", "altitude_ft": 1200},
        {
            "speaker": "tower",
            "callsign": "CSN",
            "intent": "cleared to land",
            "runway_in_use": "28",
            "runway": "28",
            "wind": "270/08",
        },
        {"callsign": "CSN", "intent": "downwind", "phase": "circuit", "zone": "downwind"},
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
    t.ingest(row(1, "אלפא ברבו צ'רלי"), FakeAPI({"callsign": "ABC", "position_point": "ARENA", "phase": "inbound"}))
    t2 = follow_feed(Tracker(cfg, root=tmp_path))  # fresh process, no LLM
    ac = t2.snapshot()["aircraft"][0]
    assert ac["callsign"] == "ABC" and ac["position_label"] == "Arena" and len(t2.snapshot()["feed"]) == 1


def test_ground_aircraft_drops_stale_altitude(tmp_path):
    t, _ = make(tmp_path)
    api = FakeAPI(
        {"callsign": "CYZ", "phase": "inbound", "altitude_ft": 2000},
        {"callsign": "CYZ", "phase": "taxiing", "zone": "taxiway"},
    )
    t.ingest(row(1, "צ'רלי יאנקי זולו"), api)
    t.ingest(row(2, "צ'רלי יאנקי זולו הסעה"), api)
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


def test_traffic_is_in_the_prompt_and_a_garbled_callsign_snaps_to_it(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC, CSN])
    api = FakeAPI({"callsign": "CWC", "intent": "downwind", "phase": "circuit", "zone": "downwind"})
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
    rec = ingest1(
        t, row(1, "צ'רלי וויסקי קילו עם הרוח"), FakeAPI({"callsign": "CWC", "zone": "downwind", "phase": "circuit"})
    )
    assert rec["callsign"] == "CWK" and rec["aircraft"][0]["confirmed"] is False and "xpdr" not in rec
    by = {a["callsign"]: a for a in t.snapshot()["aircraft"]}
    assert set(by) == {"CWK", "CWC"} and by["CWK"]["heard_radio"] and not by["CWC"]["heard_radio"]


def test_llm_cannot_pick_a_transponder_callsign_the_words_do_not_support(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC])
    api = FakeAPI({"callsign": "CWC", "intent": "inbound"})  # LLM picks the aircraft that is around ...
    rec = ingest1(t, row(1, "צ'רלי סיירה נובמבר שפיים"), api)  # ... but the pilot clearly said CSN
    assert rec["callsign"] == "CSN" and "xpdr" not in rec and rec["aircraft"][0]["confirmed"] is False


def test_clean_callsign_off_the_roster_is_a_new_aircraft_not_a_mishearing(tmp_path):
    # the bursts only sample the traffic: DBA can talk minutes before a burst sees it
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC, CSN])
    api = FakeAPI(
        {"callsign": "DBA", "intent": "request taxi", "phase": "taxiing", "runway_in_use": "28", "wind": "280/10"}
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
        FakeAPI({"callsign": "YBA", "intent": "request taxi", "runway_in_use": "28"}),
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
    rec = ingest1(t, row(1, "וויסקי קילו עם הרוח"), FakeAPI({"callsign": "WK"}))  # last two letters of CWK and of DWK
    assert rec["callsign"] is None and rec["aircraft"][0]["match"] == "none"


def test_roster_is_the_aircraft_list_with_the_radio_merged_in(tmp_path):
    from datetime import datetime

    t, cfg = make(tmp_path)
    t.clock = lambda: datetime(2026, 11, 30, 6, 1, 0, tzinfo=UTC)
    xpdr_log(tmp_path, cfg, [CWC, CSN, {"hex": "7394f9", "callsign": "CGR", "ga": True, "alt_ft": 500, "msgs": 3}])
    t.ingest(row(1, "צ'רלי וויסקי צ'רלי עם הרוח"), FakeAPI({"callsign": "CWC", "zone": "downwind", "phase": "circuit"}))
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
    t.ingest(row(1, "צ'רלי וויסקי צ'רלי עם הרוח"), FakeAPI({"callsign": "CWC", "zone": "downwind"}))
    t.clock = lambda: datetime(2026, 11, 30, 6, 10, 0, tzinfo=UTC)
    assert [a["callsign"] for a in t.snapshot()["aircraft"]] == ["CWC"]  # 9 minutes: still on the list
    t.clock = lambda: datetime(2026, 11, 30, 6, 20, 0, tzinfo=UTC)
    assert t.snapshot()["aircraft"] == [] and "CWC" in t.aircraft  # nothing for > window_s: gone, history kept


def test_without_a_recent_burst_the_picture_is_radio_only(tmp_path):
    t, cfg = make(tmp_path)  # no transponder log at all
    rec = ingest1(t, row(1, "צ'רלי סיירה נובמבר מונית"), FakeAPI({"callsign": "CSN", "phase": "taxiing"}))
    assert rec["callsign"] == "CSN" and rec["aircraft"][0]["match"] == "exact"
    assert [a["callsign"] for a in t.snapshot()["aircraft"]] == ["CSN"] and t.snapshot()["baseline"] is False


def test_snapped_callsign_replays_the_same(tmp_path):
    t, cfg = make(tmp_path)
    xpdr_log(tmp_path, cfg, [CWC, CSN])
    t.ingest(row(1, "יאנקי וויסקי צ'רלי עם הרוח"), FakeAPI({"callsign": "YWC", "zone": "downwind"}))
    t2 = Tracker(cfg, root=tmp_path)  # fresh process, replays the transcript log, no LLM
    assert "CWC" in t2.aircraft and "YWC" not in t2.aircraft


def test_lone_charlie_is_not_expanded_to_a_known_aircraft(tmp_path):
    t, _ = make(tmp_path)
    text = "צ'רלי, מותר לנחות מסלול 28"
    out = t._resolve_aircraft({"callsign": "CXY", "role": "addressee"}, text, {"CWC": 2}, {}, [])
    assert out["callsign"] is None and out["match"] == "none"
