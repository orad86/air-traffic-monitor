import pytest

from sdr_aviation import aircraft as ac
from sdr_aviation.airport import ZONES


def test_graph_uses_only_known_states_and_every_state_can_reach_every_other():
    for a, outs in ac._EDGES.items():
        assert a in ac.STATES and set(outs) <= set(ac.STATES) and a not in outs
    real = [s for s in ac.STATES if s != "unknown"]
    for a in real:
        for b in real:
            assert ac.min_seconds(a, b) is not None, f"{a} cannot reach {b}"  # also catches a state with no way out


def test_state_zones_exist_in_the_airport_geometry():
    assert set(ac.STATE_ZONE.values()) <= set(ZONES)
    assert set(ac.STATE_ZONE) <= set(ac.STATES)


def test_min_seconds_is_the_shortest_path():
    assert ac.min_seconds("downwind", "base") == 45 and ac.min_seconds("base", "final") == 15
    assert ac.min_seconds("downwind", "landing") == 60 + 20  # downwind -> final -> landing
    assert ac.min_seconds("final", "downwind") >= 60  # a go-around climbs out first
    assert ac.min_seconds("holding", "downwind") > 60  # holding -> lined_up -> taking_off -> climbing -> ...
    assert ac.min_seconds("taxiing", "taxiing") == 0


@pytest.mark.parametrize(
    "prev,age,new,ok",
    [
        ("downwind", 60, "base", True),
        ("downwind", 10, "base", False),  # too fast
        ("final", 30, "downwind", False),  # the circuit does not run backwards (seen in a replay)
        ("final", 57, "downwind", False),
        ("holding", 5, "downwind", False),  # ground -> circuit in 5 s (seen in a replay)
        ("crosswind", 0, "lined_up", False),
        ("taxiing", 600, "downwind", True),  # nothing heard for 10 minutes: anything is possible
        ("taxiing", 60, "downwind", False),
        ("taxiing", 200, "downwind", True),
        ("holding", 20, "taking_off", True),
        ("taking_off", 30, "climbing", True),
        ("climbing", 150, "downwind", True),
        ("climbing", 30, "downwind", False),
        (
            "taking_off",
            84,
            "downwind",
            True,
        ),  # measured 2026-12-01: CDK "number two, traffic on base" 84 s after takeoff
        ("taking_off", 104, "downwind", True),  # CDJ "downwind" 104 s after its takeoff clearance
        ("taking_off", 30, "crosswind", False),
        ("final", 30, "landing", True),
        ("landing", 10, "rollout", True),
        ("rollout", 60, "taxiing", True),
        ("final", 8, "climbing", True),  # a go-around is quick
        ("unknown", 1, "final", True),
        (None, None, "final", True),
        ("final", None, "taxiing", True),
        ("final", 1, "unknown", True),
    ],
)
def test_validate_reachability(prev, age, new, ok):
    assert ac.validate(prev, age, new)[0] is ok


def test_validate_says_why():
    ok, why = ac.validate("downwind", 10, "base")
    assert not ok and "at least 45 s" in why and "10 s" in why
    ok, why = ac.validate("final", 30, "downwind")
    assert not ok and "final -> downwind" in why
    assert ac.validate("final", 40, "taxiing")[0] is True  # landed and vacated: a legal 40 s
    assert ac.validate("downwind", 5, "banana") == (False, "unknown state 'banana'")


def test_transponder_status_must_agree_with_the_state():
    assert ac.validate("taxiing", 10, "holding", "airborne")[0] is False  # the transponder says it is flying
    assert ac.validate("downwind", 60, "base", "ground")[0] is False  # the transponder says it is on the ground
    assert ac.validate("downwind", 60, "base", "airborne")[0] is True
    assert ac.validate("holding", 10, "lined_up", "ground")[0] is True
    assert ac.validate("final", 30, "landing", "ground")[0] is True  # touching down: either status fits
    assert ac.validate("lined_up", 10, "taking_off", "airborne")[0] is True  # just rotated
    assert (
        ac.validate("holding", 1000, "level", "ground")[0] is False
    )  # even a stale history cannot beat the transponder


def test_uncertainty_grows_with_time_and_is_capped():
    assert (
        ac.uncertainty_m("downwind", 0) < ac.uncertainty_m("downwind", 60) < ac.uncertainty_m("downwind", 6000) == 8000
    )
    assert ac.uncertainty_m("taxiing", 0) < ac.uncertainty_m("taxiing", 120) <= 500
    assert ac.uncertainty_m("parked", 10000) == 100 < ac.uncertainty_m("taxiing", 10000)
    assert ac.uncertainty_m("downwind", -5) == ac.uncertainty_m("downwind", 0)


def test_from_legacy_phase_and_zone():
    f = ac.from_legacy
    assert (
        f("taxiing", "taxiway") == "taxiing"
        and f("holding", "holding_point") == "holding"
        and f("takeoff", "runway") == "taking_off"
    )
    assert (
        f("circuit", "downwind") == "downwind" and f("circuit", None) == "overhead" and f("landing", "final") == "final"
    )
    assert (
        f("landing", None) == "landing" and f("departing", "departure") == "climbing" and f("airborne", None) == "level"
    )
    assert (
        f(None, "base") == "base"
        and f("unknown", None) is None
        and f(None, None) is None
        and f("inbound", "inbound") == "inbound"
    )


def test_infer_between_messages_from_the_transponder():
    assert ac.infer("holding", "airborne", "climbing") == ("climbing", "transponder says airborne")
    assert ac.infer("taxiing", "airborne", None) == ("level", "transponder says airborne")
    assert ac.infer("downwind", "ground", None) == ("rollout", "transponder says on the ground")
    assert ac.infer("downwind", "airborne", None) == ("downwind", None) and ac.infer("taxiing", None, None) == (
        "taxiing",
        None,
    )
    assert ac.infer("unknown", "airborne", None) == ("unknown", None) and ac.infer("landing", "ground", None) == (
        "landing",
        None,
    )


def test_check_updates_counts_impossible_jumps():
    ups = [
        {"callsign": "CK", "ts": 0, "state": "crosswind"},
        {"callsign": "CK", "ts": 2, "state": "lined_up"},  # 2 s: impossible
        {"callsign": "CSN", "ts": 0, "state": "final"},
        {"callsign": "CSN", "ts": 57, "state": "downwind"},  # backwards
        {"callsign": "CWC", "ts": 0, "state": "downwind"},
        {"callsign": "CWC", "ts": 60, "state": "base"},  # fine
        {"callsign": "CWC", "ts": 90, "state": "final"},
    ]
    bad = ac.check_updates(ups)
    assert [(b["callsign"], b["prev"], b["new"]) for b in bad] == [
        ("CK", "crosswind", "lined_up"),
        ("CSN", "final", "downwind"),
    ]
    assert ac.check_updates([]) == []


def test_no_shortcut_after_takeoff_or_go_around():
    """Edge timings are only minimums, so cheap hops through hub states (level, inbound, descending, outbound) could add up to
    an impossible path. After leaving the runway nothing may reach a descent, the circuit or an approach quickly."""
    # from climbing (taking_off adds 10 s); tight LLHZ circuits reach downwind 84-104 s after the takeoff clearance (2026-12-01)
    floors = {
        "descending": 60,
        "inbound": 80,
        "overhead": 80,
        "crosswind": 40,
        "downwind": 60,
        "base": 100,
        "final": 110,
    }
    for goal, floor in floors.items():
        assert ac.min_seconds("climbing", goal) >= floor, (goal, ac.min_seconds("climbing", goal))
        assert ac.min_seconds("taking_off", goal) >= floor + 10, (goal, ac.min_seconds("taking_off", goal))
    # a go-around from final: climb out, turn crosswind, fly downwind
    assert (
        ac.min_seconds("final", "crosswind") >= 45
        and ac.min_seconds("final", "downwind") >= 65
        and ac.min_seconds("final", "base") >= 110
    )
    assert ac.min_seconds("landing", "downwind") >= 70
    assert ac.min_seconds("holding", "downwind") >= 85 and ac.min_seconds("taxiing", "final") >= 140


def test_project_moves_an_unheard_aircraft_along_its_expected_path():
    assert ac.project("downwind", 30) == ("downwind", None)
    assert ac.project("downwind", 130)[0] == "base"
    assert ac.project("final", 70)[0] == "landing"
    assert ac.project("final", 150)[0] == "taxiing"  # landed (60) -> rollout (20) -> taxiing (60)
    assert ac.project("taking_off", 50)[0] == "climbing"
    assert ac.project("level", 320)[0] == "unknown"  # nothing heard for STALE_S: unknown, not "still level"
    assert ac.project("final", 600)[0] == "unknown"  # a final 10 minutes ago is not drawn on final
    assert ac.project("parked", 3600) == ("parked", None)
    assert ac.project(None, 100) == (None, None) and ac.project("unknown", 999) == ("unknown", None)
    st, why = ac.project("base", 60)
    assert st == "final" and "base" in why


def test_leg_progress_moves_along_the_leg_then_turns():
    assert ac.leg_progress("downwind", 0) == ("downwind", 0.0)
    assert ac.leg_progress("downwind", 60) == ("downwind", 0.5)
    st, f = ac.leg_progress("downwind", 120 + 9)  # downwind takes 120 s, then base (45 s)
    assert st == "base" and abs(f - 0.2) < 1e-9
    assert ac.leg_progress("climbing", 600) == ("climbing", 1.0)  # stays at the end of its leg
    assert ac.leg_progress("holding", 30) == ("holding", None) and ac.leg_progress(None, 5) == (None, None)


def test_a_clearance_lives_only_while_it_fits_the_state():
    f = ac.clearance_fits
    assert f("cleared takeoff", "lined_up") and f("cleared for takeoff 28", "taking_off")
    assert not f("cleared takeoff", "base") and not f(
        "cleared takeoff", "climbing"
    )  # CDJ reported base with "cleared takeoff"
    assert (
        f("cleared to land 28", "final")
        and f("cleared touch and go", "base")
        and not f("cleared to land 28", "rollout")
    )
    assert f("number two", "downwind") and not f("number two", "taxiing") and not f("number two", "parked")
    assert f("hold short", "holding") and not f("hold short", "downwind")
    assert not f(None, "final") and not f("number two", "unknown") and f("squawk 7000", "level")


def test_sequenced_behind_finds_the_leg_of_the_traffic_ahead():
    f = ac.sequenced_behind
    assert f("צ'רלי סיירה נובמבר, מספר שתיים, לפניך בפיינל.") == "final"  # CSN, 2026-12-01 11:30:40
    assert f("צ'רלי דלתא קילו, מספר שתיים לפניך בבסיס מתרגל.") == "base"  # CDK 11:38:14
    assert f("CSN number two, follow the traffic on final") == "final"
    assert f("צ'רלי סיירה נובמבר, משוחררים, מספר 3, לפניך אמצעי עם הרוח מלאה.") == "downwind"
    assert f("צ'רלי דלתא ג'ולייט, פיינל, אחד אפס") is None  # a pilot's own report: no sequence
    assert f("CWC report base") is None and f("") is None and f(None) is None
    assert ac.behind("final") == "base" and ac.behind("base") == "downwind" and ac.behind("downwind") == "downwind"
    assert ac.behind("base", "final") == "downwind"  # CDJ: "number two, traffic on base" and the model said final
    assert (
        ac.behind("final", "final") == "base"
        and ac.behind("final", "downwind") is None
        and ac.behind("base", "climbing") is None
    )
    assert ac.behind("downwind", "downwind") is None and ac.behind("downwind", "base") == "downwind"


def test_sequence_number_rank_and_side():
    assert ac.sequence_number("number two") == 2 and ac.sequence_number("Number 3, follow traffic") == 3
    assert (
        ac.sequence_number("מספר שתיים") == 2
        and ac.sequence_number("cleared to land") is None
        and ac.sequence_number(None) is None
    )
    assert (
        ac.rank("downwind", 0.5) == 1.5
        and ac.rank("final", 1) == 4
        and ac.rank("landing", None) == 4
        and ac.rank("taxiing", 0) is None
    )
    assert (
        ac.from_rank(2.25) == ("base", 0.25)
        and ac.from_rank(-1) == ("crosswind", 0.0)
        and ac.from_rank(9)[0] == "final"
    )
    assert (
        ac.side_said("right", ["בימנית לתחילת עם הרוח"])
        and not ac.side_said("left", ["downwind 28"])
        and not ac.side_said(None, ["x"])
    )


def test_clearance_fits_go_around_but_not_good_day():
    assert ac.clearance_fits("go around", "final") and ac.clearance_fits("go-around", "base")
    assert ac.clearance_fits("good day", "taxiing")  # a farewell is not a landing clearance
