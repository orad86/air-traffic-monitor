"""Characterization test: a scripted session through the whole Tracker (LLM answers -> checks -> state machine ->
transponder merge -> view), compared with a committed result. It pins behaviour across refactors: when it fails,
either the refactor changed behaviour by mistake, or the change is intended and the golden file is regenerated with

    UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py

and the diff of tests/golden/session.json is explained in the PR.
"""

import json
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from sdr_aviation import config, schema, transponder
from sdr_aviation.picture import Tracker

GOLDEN = Path(__file__).parent / "golden" / "session.json"
T0 = datetime(2026, 12, 1, 9, 0, 0, tzinfo=UTC)
CFG = config.load() | {"storage": {"audio_dir": "a", "log_dir": "l"}}


@pytest.fixture(autouse=True)
def israel_time(monkeypatch):
    """The prompt prints local clock times: pin the zone so the result does not depend on the machine."""
    monkeypatch.setenv("TZ", "Asia/Jerusalem")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


class FakeLLM:
    """Hands out queued answers and records the user prompts."""

    def __init__(self):
        self.answers, self.prompts = [], []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.prompts.append(kw["messages"][1]["content"])
        content = json.dumps(self.answers.pop(0))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=SimpleNamespace(total_tokens=1)
        )


def msg(text, *aircraft, intent="x"):
    return {
        "aircraft": [{"callsign": c, "role": r, "heard": None} for c, r in aircraft],
        "text": text,
        "reply_to": None,
        "intent": intent,
        "summary_en": "s",
    }


def tx(speaker, *messages, confidence="high", **airport):
    return {
        "speaker": speaker,
        "confidence": confidence,
        "airport": {k: airport.get(k) for k in schema.AIRPORT_KEYS},
        "messages": list(messages),
    }


def upd(cs, state, messages, confidence="high", **facts):
    return {"callsign": cs, "state": state, "messages": messages, "confidence": confidence, "reason": "r"} | {
        k: facts.get(k) for k in schema.UPDATE_KEYS
    }


def answer(*transmissions, updates=()):
    return {"transmissions": list(transmissions), "aircraft_updates": list(updates)}


def row(at_s, text, pieces=None):
    ts = T0 + timedelta(seconds=at_s)
    r = {
        "id": ts.strftime("%Y-%m-%dT%H%M%SZ"),
        "ts_utc": ts.isoformat(),
        "ts_local": (ts + timedelta(hours=2)).isoformat(),
        "duration_s": 6.0,
        "audio": f"a/{at_s}.wav",
        "text": text,
    }
    return r | ({"pieces": pieces} if pieces else {})


TOWER = "Charlie Whiskey Charlie number two traffic ahead on base. Charlie Delta Kilo cleared to land 28 wind 270 at 8."
SESSION = [  # (seconds after T0, row text, pieces or None, LLM answers for this clip)
    (
        0,
        "Charlie Whiskey Charlie downwind 28",
        None,
        [
            answer(
                tx("aircraft", msg("Charlie Whiskey Charlie downwind 28", ("CWC", "sender"))),
                updates=[upd("CWC", "downwind", [1], runway="28")],
            )
        ],
    ),
    (
        20,
        TOWER,
        [{"start_s": 0.0, "text": TOWER, "attempts": 1}],
        [
            answer(
                tx(
                    "tower",
                    msg("Charlie Whiskey Charlie number two traffic ahead on base.", ("CWC", "addressee")),
                    msg("Charlie Delta Kilo cleared to land 28 wind 270 at 8.", ("CDK", "addressee")),
                    runway_in_use="28",
                    wind="270/08",
                ),
                updates=[
                    upd("CWC", "downwind", [1], clearance="number two"),
                    upd("CDK", "final", [2], clearance="cleared to land 28", runway="28"),
                ],
            )
        ],
    ),
    (  # a garbled first letter: the model's YDK is snapped to CDK
        30,
        "Yankee Delta Kilo cleared to land",
        None,
        [
            answer(
                tx("aircraft", msg("Yankee Delta Kilo cleared to land", ("YDK", "sender"))),
                updates=[upd("YDK", "final", [1])],
            )
        ],
    ),
    (  # the model changes the words twice: the clip falls back to raw, low-confidence messages
        45,
        "Charlie Sierra November ready",
        None,
        [
            answer(tx("aircraft", msg("Charlie Sierra November is ready", ("CSN", "sender")))),
            answer(tx("aircraft", msg("Charlie Sierra November ready now", ("CSN", "sender")))),
        ],
    ),
    (  # a short form of an aircraft only the transponder knows
        60,
        "Sierra November taxi holding point 28",
        None,
        [
            answer(
                tx("aircraft", msg("Sierra November taxi holding point 28", ("SN", "sender"))),
                updates=[upd("CSN", "taxiing", [1], runway="28")],
            )
        ],
    ),
    (
        90,
        "Charlie Whiskey Charlie base",
        None,
        [
            answer(
                tx("aircraft", msg("Charlie Whiskey Charlie base", ("CWC", "sender"))),
                updates=[upd("CWC", "base", [1])],
            )
        ],
    ),
    (  # an unreliable transmission changes nothing
        95,
        "Whiskey Charlie mumble",
        None,
        [answer(tx("aircraft", msg("Whiskey Charlie mumble", ("CWC", "sender")), confidence="low"))],
    ),
    (
        130,
        "Charlie Delta Kilo vacating",
        None,
        [
            answer(
                tx("aircraft", msg("Charlie Delta Kilo vacating", ("CDK", "sender"))),
                updates=[upd("CDK", "rollout", [1])],
            )
        ],
    ),
    (  # an impossible jump (base -> downwind in seconds): accepted with low confidence and flagged
        150,
        "Charlie Whiskey Charlie downwind again",
        None,
        [
            answer(
                tx("aircraft", msg("Charlie Whiskey Charlie downwind again", ("CWC", "sender"))),
                updates=[upd("CWC", "downwind", [1])],
            )
        ],
    ),
    (  # a clean callsign nobody saw yet; the reporting point and the altitude come from the words
        170,
        "צ'רלי הוטל פאפא מבצרה 1200",
        None,
        [
            answer(
                tx("aircraft", msg("צ'רלי הוטל פאפא מבצרה 1200", ("CHP", "sender"))),
                updates=[upd("CHP", "inbound", [1])],
            )
        ],
    ),
]
BURSTS = [
    (
        -30,
        [
            {"hex": "7394e3", "callsign": "CWC", "type": "C152", "ga": True, "alt_ft": 900, "msgs": 9},
            {"hex": "7394f4", "callsign": "CSN", "type": "C172", "ga": True, "alt_ft": 100, "msgs": 7},
            {
                "hex": "7394a1",
                "callsign": "CDK",
                "type": "P28A",
                "ga": True,
                "alt_ft": 1500,
                "vrate": -500,
                "lat": 32.17,
                "lon": 34.79,
                "msgs": 30,
            },
        ],
    ),
    (
        140,
        [
            {"hex": "7394e3", "callsign": "CWC", "type": "C152", "ga": True, "alt_ft": 700, "vrate": -400, "msgs": 9},
            {"hex": "7394a1", "callsign": "CDK", "type": "P28A", "ga": True, "on_ground": True, "msgs": 12},
        ],
    ),
]
VIEWS = (171, 260, 500, 1300)
STATIC_AIRPORT = (
    "circuits",
    "points",
    "runway",
    "runway_ids",
    "icao",
    "lat",
    "lon",
    "frequency",
)  # seconds after T0: right after the last call, then as the states age


def _rounded(x):
    if isinstance(x, float):
        return round(x, 5)
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_rounded(v) for v in x]
    return x


def run_session(root: Path) -> dict:
    for at, aircraft in BURSTS:
        transponder.log_burst({"ts": (T0 + timedelta(seconds=at)).isoformat(), "aircraft": aircraft}, CFG, root)
    t = Tracker(CFG, root=root)
    llm = FakeLLM()
    records = []
    for at, text, pieces, answers in SESSION:
        t.clock = lambda at=at: T0 + timedelta(seconds=at)
        llm.answers += answers
        records.append(t.ingest(row(at, text, pieces), llm))
    views = {}
    for at in VIEWS:
        t.clock = lambda at=at: T0 + timedelta(seconds=at)
        snap = t.snapshot()
        snap.pop("api_calls_today")
        if views:  # the airport geometry is the same in every view: keep it once
            snap["airport"] = {k: v for k, v in snap["airport"].items() if k not in STATIC_AIRPORT}
        views[str(at)] = snap
    replayed = Tracker(CFG, root=root)  # a fresh process rebuilds the same state from the log, without the LLM
    replayed.clock = t.clock
    replay_view = replayed.snapshot()
    replay_view.pop("api_calls_today")
    assert replay_view["aircraft"] == views[str(VIEWS[-1])]["aircraft"]
    return _rounded({"prompts": llm.prompts, "records": records, "views": views})


def test_golden_session(tmp_path):
    got = json.loads(json.dumps(run_session(tmp_path), ensure_ascii=False, sort_keys=True))
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(got, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    want = json.loads(GOLDEN.read_text(encoding="utf-8"))
    for key in ("prompts", "records", "views"):
        assert got[key] == want[key], f"{key} changed (see the module docstring)"
