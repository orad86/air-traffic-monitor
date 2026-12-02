import pytest

from sdr_aviation import aircraft as ac
from sdr_aviation.airport import ZONES


def test_graph_uses_only_known_states_and_every_state_can_reach_every_other():
    for a, outs in ac._EDGES.items():
        assert a in ac.STATES and set(outs) <= set(ac.STATES) and a not in outs
    real = [s for s in ac.STATES if s != "unknown"]
    for a in real:
        for b in real:
            assert ac.min_seconds(a, b) is not None, f"{a} cannot reach {b}"      # also catches a state with no way out


def test_state_zones_exist_in_the_airport_geometry():
    assert set(ac.STATE_ZONE.values()) <= set(ZONES)
    assert set(ac.STATE_ZONE) <= set(ac.STATES)


def test_min_seconds_is_the_shortest_path():
    assert ac.min_seconds("downwind", "base") == 30 and ac.min_seconds("base", "final") == 15
    assert ac.min_seconds("downwind", "landing") == 40 + 20                         # downwind -> final -> landing
    assert ac.min_seconds("final", "downwind") >= 120                                # a go-around climbs out first
    assert ac.min_seconds("holding", "downwind") > 60                               # holding -> lined_up -> taking_off -> climbing -> ...
    assert ac.min_seconds("taxiing", "taxiing") == 0


@pytest.mark.parametrize("prev,age,new,ok", [
    ("downwind", 60, "base", True),
    ("downwind", 10, "base", False),                  # too fast
    ("final", 109, "downwind", False),                # the circuit does not run backwards (seen in a replay)
    ("final", 57, "downwind", False),
    ("holding", 5, "downwind", False),                # ground -> circuit in 5 s (seen in a replay)
    ("crosswind", 0, "lined_up", False),
    ("taxiing", 600, "downwind", True),               # nothing heard for 10 minutes: anything is possible
    ("taxiing", 100, "downwind", False),
    ("taxiing", 200, "downwind", True),
    ("holding", 20, "taking_off", True),
    ("taking_off", 30, "climbing", True),
    ("climbing", 150, "downwind", True),
    ("climbing", 60, "downwind", False),
    ("final", 30, "landing", True), ("landing", 10, "rollout", True), ("rollout", 60, "taxiing", True),
    ("final", 8, "climbing", True),                   # a go-around is quick
    ("unknown", 1, "final", True), (None, None, "final", True), ("final", None, "taxiing", True),
    ("final", 1, "unknown", True),
])
def test_validate_reachability(prev, age, new, ok):
    assert ac.validate(prev, age, new)[0] is ok


def test_validate_says_why():
    ok, why = ac.validate("downwind", 10, "base")
    assert not ok and "at least 30 s" in why and "10 s" in why
    ok, why = ac.validate("final", 30, "downwind")
    assert not ok and "final -> downwind" in why
    assert ac.validate("final", 40, "taxiing")[0] is True                          # landed and vacated: a legal 40 s
    assert ac.validate("downwind", 5, "banana") == (False, "unknown state 'banana'")


def test_transponder_status_must_agree_with_the_state():
    assert ac.validate("taxiing", 10, "holding", "airborne")[0] is False              # the transponder says it is flying
    assert ac.validate("downwind", 30, "base", "ground")[0] is False                 # the transponder says it is on the ground
    assert ac.validate("downwind", 30, "base", "airborne")[0] is True
    assert ac.validate("holding", 10, "lined_up", "ground")[0] is True
    assert ac.validate("final", 30, "landing", "ground")[0] is True                  # touching down: either status fits
    assert ac.validate("lined_up", 10, "taking_off", "airborne")[0] is True          # just rotated
    assert ac.validate("holding", 1000, "level", "ground")[0] is False               # even a stale history cannot beat the transponder


def test_uncertainty_grows_with_time_and_is_capped():
    assert ac.uncertainty_m("downwind", 0) < ac.uncertainty_m("downwind", 60) < ac.uncertainty_m("downwind", 6000) == 8000
    assert ac.uncertainty_m("taxiing", 0) < ac.uncertainty_m("taxiing", 120) <= 500
    assert ac.uncertainty_m("parked", 10000) == 100 < ac.uncertainty_m("taxiing", 10000)
    assert ac.uncertainty_m("downwind", -5) == ac.uncertainty_m("downwind", 0)


def test_from_legacy_phase_and_zone():
    f = ac.from_legacy
    assert f("taxiing", "taxiway") == "taxiing" and f("holding", "holding_point") == "holding" and f("takeoff", "runway") == "taking_off"
    assert f("circuit", "downwind") == "downwind" and f("circuit", None) == "overhead" and f("landing", "final") == "final"
    assert f("landing", None) == "landing" and f("departing", "departure") == "climbing" and f("airborne", None) == "level"
    assert f(None, "base") == "base" and f("unknown", None) is None and f(None, None) is None and f("inbound", "inbound") == "inbound"


def test_infer_between_messages_from_the_transponder():
    assert ac.infer("holding", "airborne", "climbing") == ("climbing", "transponder says airborne")
    assert ac.infer("taxiing", "airborne", None) == ("level", "transponder says airborne")
    assert ac.infer("downwind", "ground", None) == ("rollout", "transponder says on the ground")
    assert ac.infer("downwind", "airborne", None) == ("downwind", None) and ac.infer("taxiing", None, None) == ("taxiing", None)
    assert ac.infer("unknown", "airborne", None) == ("unknown", None) and ac.infer("landing", "ground", None) == ("landing", None)


def test_check_updates_counts_impossible_jumps():
    ups = [{"callsign": "CK", "ts": 0, "state": "crosswind"}, {"callsign": "CK", "ts": 2, "state": "lined_up"},       # 2 s: impossible
           {"callsign": "CSN", "ts": 0, "state": "final"}, {"callsign": "CSN", "ts": 57, "state": "downwind"},       # backwards
           {"callsign": "CWC", "ts": 0, "state": "downwind"}, {"callsign": "CWC", "ts": 60, "state": "base"},        # fine
           {"callsign": "CWC", "ts": 90, "state": "final"}]
    bad = ac.check_updates(ups)
    assert [(b["callsign"], b["prev"], b["new"]) for b in bad] == [("CK", "crosswind", "lined_up"), ("CSN", "final", "downwind")]
    assert ac.check_updates([]) == []


def test_no_shortcut_after_takeoff_or_go_around():
    """Edge timings are only minimums, so cheap hops through hub states (level, inbound, descending, outbound) could add up to
    an impossible path. After leaving the runway nothing may reach a descent, the circuit or an approach quickly."""
    floors = {"descending": 60, "inbound": 80, "overhead": 80, "crosswind": 80, "downwind": 110, "base": 110, "final": 110}
    for start in ("taking_off", "climbing"):
        for goal, floor in floors.items():
            assert ac.min_seconds(start, goal) >= floor, (start, goal, ac.min_seconds(start, goal))
    # a go-around from final: climb out, turn crosswind, fly downwind
    assert ac.min_seconds("final", "crosswind") >= 90 and ac.min_seconds("final", "downwind") >= 120 and ac.min_seconds("final", "base") >= 120
    assert ac.min_seconds("landing", "downwind") >= 120
    assert ac.min_seconds("holding", "downwind") >= 120 and ac.min_seconds("taxiing", "final") >= 150


def test_project_moves_an_unheard_aircraft_along_its_expected_path():
    assert ac.project("downwind", 30) == ("downwind", None)
    assert ac.project("downwind", 130)[0] == "base"
    assert ac.project("final", 70)[0] == "landing"
    assert ac.project("final", 150)[0] == "taxiing"                  # landed (60) -> rollout (20) -> taxiing (60)
    assert ac.project("taking_off", 50)[0] == "climbing"
    assert ac.project("level", 320)[0] == "unknown"                  # nothing heard for STALE_S: unknown, not "still level"
    assert ac.project("final", 600)[0] == "unknown"                  # a final 10 minutes ago is not drawn on final
    assert ac.project("parked", 3600) == ("parked", None)
    assert ac.project(None, 100) == (None, None) and ac.project("unknown", 999) == ("unknown", None)
    st, why = ac.project("base", 60)
    assert st == "final" and "base" in why
