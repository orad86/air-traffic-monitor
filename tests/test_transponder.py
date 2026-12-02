import gzip
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from air_traffic_monitor import config
from air_traffic_monitor import transponder as xp

CFG = config.load() | {"storage": {"audio_dir": "a", "log_dir": "l"}}
REG = {
    "7394e3": {"reg": "4X-CWC", "type": "C152"},
    "7394f4": {"reg": "4X-CSN", "type": "C152"},
    "739434": {"reg": "4X-CWH", "type": "C172"},
    "738064": {"reg": "4X-EKB", "type": "B738"},
    "73922e": {"reg": "4X-CXZ", "type": None},
}
T0 = datetime(2026, 12, 1, 9, 0, 0, tzinfo=UTC)


def ac(hex_, **kw):
    return {"hex": hex_, "messages": 10, "seen": 1.0, "rssi": -10.0} | kw


DOC = {
    "aircraft": [
        ac("7394e3", alt_baro=550, flight="4XCWC   "),  # Mode S + flight ID (Comm-B)
        ac("7394f4", alt_baro=400),  # no flight ID: registry gives CSN
        ac("73922e", alt_baro="ground"),  # ground flag
        ac("738064", alt_baro="ground", flight="ELY221  "),  # airliner at Ben Gurion
        ac("738065", alt_baro=200),  # Israeli, unknown to the registry: kept, no callsign
        ac("7394e4", alt_baro=7000),  # too high
        ac("4d24b5", alt_baro=2000, flight="WMT5600 ", lat=32.2, lon=34.9),  # airline callsign: dropped
        ac("739584", alt_baro=800, lat=32.2, lon=34.85, flight="4XHSI   "),  # ADS-B GA near the field
        ac("3c4ec7", alt_baro=2350, lat=32.5, lon=35.0),  # foreign, 20+ nm away
        ac("zzzzzz", alt_baro=100),  # junk address
    ]
}


def test_build_registry_keeps_israeli_4x_rows():
    csv = "\n".join(
        [
            "000001;;;10;;;",
            "7394E3;4X-CWC;C152;00;;;",
            "738064;4X-EKB;B738;00;;;",
            "3c4ec7;D-ACVG;A333;00;;;",
            "7394AA;N123;C172;00;;;",
            "bad;line",
        ]
    )
    reg = xp.build_registry(gzip.compress(csv.encode()))
    assert reg == {"7394e3": {"reg": "4X-CWC", "type": "C152"}, "738064": {"reg": "4X-EKB", "type": "B738"}}


def test_update_registry_keeps_manual_entries(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"aircraft": {"7394aa": {"reg": "4X-CXX", "type": None, "manual": True}}}))
    n = xp.update_registry(p, fetch=lambda: gzip.compress(b"7394E3;4X-CWC;C152;00;;;"))
    assert n == 2 and set(xp._read_registry(p)) == {"7394aa", "7394e3"}


def test_parse_picks_local_traffic_with_callsigns():
    out = {a["hex"]: a for a in xp.parse(DOC, REG, CFG)}
    assert set(out) == {"7394e3", "7394f4", "73922e", "738065", "739584"}
    assert out["7394e3"]["callsign"] == "CWC" and out["7394e3"]["alt_ft"] == 550 and out["7394e3"]["type"] == "C152"
    assert out["7394f4"]["callsign"] == "CSN"  # from the registry, no flight ID heard
    assert out["73922e"]["on_ground"] is True and "alt_ft" not in out["73922e"]
    assert "callsign" not in out["738065"]
    assert out["739584"]["callsign"] == "HSI" and out["739584"]["dist_nm"] < 3  # ADS-B: position and distance


def test_parse_ordering_local_ga_first():
    out = xp.parse(DOC, REG, CFG)
    assert out[0]["ga"] and out[-1]["hex"] == "739584" or out[-1]["ga"] is True


def test_flight_id_wins_over_registry():
    a = xp.parse({"aircraft": [ac("7394e3", alt_baro=300, flight="4XZZZ")]}, REG, CFG)[0]
    assert a["callsign"] == "ZZZ" and a["reg"] == "4X-CWC"


def _write(tmp_path, offsets_alts):
    for off, rows in offsets_alts:
        xp.log_burst({"ts": (T0 + timedelta(seconds=off)).isoformat(), "aircraft": rows}, CFG, tmp_path)


def test_traffic_at_window_trend_and_age(tmp_path):
    cwc = lambda alt, **kw: {"hex": "7394e3", "callsign": "CWC", "ga": True, "alt_ft": alt, "msgs": 9} | kw
    _write(
        tmp_path,
        [
            (-400, [cwc(300)]),  # outside the 180 s window
            (-120, [cwc(500), {"hex": "7394f4", "callsign": "CSN", "ga": True, "alt_ft": 900}]),
            (-60, [cwc(700)]),
            (30, [cwc(2000)]),
        ],
    )  # in the future of the query
    t = {a["callsign"]: a for a in xp.traffic_at(T0, CFG, tmp_path)}
    assert t["CWC"]["alt_ft"] == 700 and t["CWC"]["age_s"] == 60 and t["CWC"]["trend"] == "climbing"
    assert t["CSN"]["age_s"] == 120 and t["CSN"]["trend"] is None  # one sample: no trend
    assert xp.traffic_at(T0 - timedelta(hours=2), CFG, tmp_path) == []
    assert xp.callsigns(xp.traffic_at(T0, CFG, tmp_path)) == [
        "CWC",
        "CSN",
    ]  # same-age tie broken by freshness: CWC is newer


def test_traffic_at_vrate_and_level(tmp_path):
    _write(
        tmp_path,
        [
            (
                -90,
                [
                    {"hex": "a", "callsign": "AAA", "ga": True, "alt_ft": 800, "vrate": -700},
                    {"hex": "b", "callsign": "BBB", "ga": True, "alt_ft": 800},
                ],
            ),
            (-30, [{"hex": "b", "callsign": "BBB", "ga": True, "alt_ft": 825}]),
        ],
    )
    t = {a["callsign"]: a for a in xp.traffic_at(T0, CFG, tmp_path)}
    assert t["AAA"]["trend"] == "descending" and t["BBB"]["trend"] == "level"


def test_traffic_at_sees_new_bursts_in_a_cached_file(tmp_path):
    _write(tmp_path, [(-50, [{"hex": "a", "callsign": "AAA", "ga": True}])])
    assert xp.callsigns(xp.traffic_at(T0, CFG, tmp_path)) == ["AAA"]
    _write(tmp_path, [(-10, [{"hex": "b", "callsign": "BBB", "ga": True}])])
    assert xp.callsigns(xp.traffic_at(T0, CFG, tmp_path)) == ["BBB", "AAA"]  # freshest first


def test_prompt_line_and_describe():
    t = [
        {
            "hex": "7394e3",
            "callsign": "CWC",
            "type": "C152",
            "alt_ft": 550,
            "trend": "climbing",
            "status": "airborne",
            "age_s": 12,
        },
        {"hex": "7394f9", "callsign": "CGR", "alt_ft": 100, "status": "ground", "age_s": 40},
        {"hex": "73922e", "callsign": None, "on_ground": True, "status": "ground", "age_s": 5},
    ]
    line = xp.prompt_line(t)
    assert (
        "CWC (C152), airborne, 550 ft climbing, 12s ago" in line
        and "CGR, on the ground (at field level), 100 ft, 40s ago" in line
    )
    assert "73922E, on the ground" in line and xp.prompt_line([]) == ""


def test_burst_runs_dump1090_and_always_stops_it(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda n: "/bin/dump1090" if n == "dump1090" else None)
    seen = {}

    class Proc:
        def __init__(self, cmd, **kw):
            seen["cmd"] = cmd
            out = cmd[cmd.index("--write-json") + 1]
            Path(out, "aircraft.json").write_text(json.dumps(DOC))
            self.stopped = False

        def poll(self):
            return None

        def terminate(self):
            seen["terminated"] = True

        def wait(self, timeout=None):
            pass

    doc = xp.burst(CFG, popen=Proc, sleep=lambda s: None)
    assert doc == DOC and seen["terminated"]
    assert (
        "--gain" in seen["cmd"] and seen["cmd"][seen["cmd"].index("--gain") + 1] == "49.6"
    )  # fixed gain: auto hears nothing


def test_burst_failure_still_terminates(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda n: "/bin/dump1090")
    seen = {}

    class Dead:
        def __init__(self, *a, **k):
            pass

        def poll(self):
            return 1

        def terminate(self):
            seen["terminated"] = True

        def wait(self, timeout=None):
            pass

    try:
        xp.burst(CFG, popen=Dead, sleep=lambda s: None)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as e:
        assert "busy" in str(e) and seen["terminated"]


def test_status_ground_air_unknown():
    assert xp.status({"on_ground": True}) == "ground"
    assert xp.status({"alt_ft": 100}) == "ground"  # GA without a squat switch: field level, not moving vertically
    assert xp.status({"alt_ft": 100}, None) == "ground"
    assert xp.status({"alt_ft": 100}, "climbing") == "airborne"  # just after rotation
    assert xp.status({"alt_ft": 180}, "descending") == "airborne"  # short final
    assert xp.status({"alt_ft": 600}) == "airborne" and xp.status({}) is None


def test_traffic_at_carries_status(tmp_path):
    _write(
        tmp_path,
        [
            (
                -60,
                [
                    {"hex": "a", "callsign": "AAA", "ga": True, "alt_ft": 100},
                    {"hex": "b", "callsign": "BBB", "ga": True, "alt_ft": 700},
                    {"hex": "c", "callsign": "CCC", "ga": True},
                ],
            )
        ],
    )
    t = {a["callsign"]: a["status"] for a in xp.traffic_at(T0, CFG, tmp_path)}
    assert t == {"AAA": "ground", "BBB": "airborne", "CCC": None}


def test_roster_needs_a_callsign_and_reports_coverage(tmp_path):
    assert xp.roster_at(T0, CFG, tmp_path) == ([], False)  # no burst at all: no baseline
    _write(
        tmp_path,
        [(-60, [{"hex": "a", "callsign": "AAA", "ga": True, "alt_ft": 500}, {"hex": "z", "ga": True, "alt_ft": 500}])],
    )  # a hex without a callsign is not on the roster
    roster, covered = xp.roster_at(T0, CFG, tmp_path)
    assert covered and [a["callsign"] for a in roster] == ["AAA"]
    _write(tmp_path, [(-30, [])])  # a burst that heard nothing is still coverage
    assert (
        xp.roster_at(T0 + timedelta(seconds=250), CFG, tmp_path)[1] is True
    )  # 280 s after the first burst, 250 s after the empty one
    assert xp.roster_at(T0 + timedelta(seconds=1000), CFG, tmp_path) == (
        [],
        False,
    )  # everything older than the 900 s window
    old, _ = xp.roster_at(T0 + timedelta(seconds=400), CFG, tmp_path)  # still WHO is around, but not how high:
    assert old[0]["stale"] and old[0]["status"] is None and old[0]["trend"] is None  # older than fresh_s (300 s)


def test_landed_aircraft_is_on_the_ground_even_though_its_altitude_trend_is_descending(tmp_path):
    a = lambda alt, **k: [{"hex": "a", "callsign": "AAA", "ga": True, "alt_ft": alt} | k]
    _write(tmp_path, [(-120, a(400)), (-60, a(100))])  # touched down: 400 ft -> 100 ft
    t = xp.traffic_at(T0, CFG, tmp_path)[0]
    assert t["trend"] == "descending" and t["status"] == "ground"
    _write(tmp_path, [(-20, a(180, vrate=-600))])  # a short final, descending right now at 180 ft
    assert xp.traffic_at(T0, CFG, tmp_path)[0]["status"] == "airborne"
