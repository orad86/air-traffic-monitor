import math

from sdr_aviation import config
from sdr_aviation.airport import Airport

ap = Airport(config.load()["airport"])


def km(a, b):
    return math.hypot((b[1] - a[1]) * 111.32 * math.cos(math.radians(a[0])), (b[0] - a[0]) * 110.57)


def test_runway_names_and_old_numbers():
    assert ap.norm_runway("28") == "28" and ap.norm_runway("runway 29") == "28"
    assert ap.norm_runway("11") == "10" and ap.norm_runway("10L") == "10"
    assert ap.norm_runway("5") is None and ap.norm_runway(None) is None


def test_runway_line_is_903m_centered_on_arp():
    a, b = ap.runway_line()
    assert abs(km(a, b) * 1000 - 903) < 5


def test_final_is_before_the_threshold_on_the_axis():
    arp = (ap.lat, ap.lon)
    f28 = ap.locate("final", "28", distance_nm=1)
    f10 = ap.locate("final", "10", distance_nm=1)
    assert f28[1] > arp[1]          # 28 lands toward the west, so final is east of the field
    assert f10[1] < arp[1]
    assert 1.8 < km(arp, f28) < 2.4


def test_circuit_is_north_of_the_runway_for_both_runways():
    assert ap.locate("downwind", "10")[0] > ap.lat + 0.01      # left-hand on 10
    assert ap.locate("downwind", "28")[0] > ap.lat + 0.01      # right-hand on 28
    assert abs(km((ap.lat, ap.lon), ap.locate("downwind", "28")) - 1.35) < 0.1


def test_explicit_side_overrides_default():
    assert ap.locate("downwind", "28", "left")[0] < ap.lat


def test_circuit_outline_is_a_closed_pattern_north_of_the_field():
    for rid in ("10", "28"):
        pts = ap.circuit(rid)
        assert len(pts) == 6
        assert pts[2][0] > ap.lat + 0.005 and pts[3][0] > ap.lat + 0.005       # crosswind and downwind corners are north of the field
        assert max(p[0] for p in pts) > ap.lat + 0.01                          # downwind ~1.35 km north
    rwy = ap.runway_line()
    assert km(ap.circuit("28")[0], rwy[0]) < 0.05 and km(ap.circuit("10")[0], rwy[1]) < 0.05   # starts at the far end
