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
