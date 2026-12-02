"""Test doubles and builders shared by the test modules. This is a support module, not a test module: test files
import from here and never from each other.

- FakeChat: the analysis model (chat completions) with queued answers; records the user prompts.
- FakeAudio: the speech-to-text model; records the requests.
- make / row / follow_feed / xpdr_log: a Tracker on a temporary root, transcript rows, a transponder burst.
- message: a flat message record (schema.flat_records) for replays.
- noise / voice / am_iq: test signals (audio at 16 kHz; raw dongle IQ at 240 kHz with an AM tone).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np

from air_traffic_monitor import config, schema
from air_traffic_monitor.picture import Tracker

CFG = config.load()
BASE = {
    "speaker": "aircraft",
    "callsign": None,
    "reply_to": None,
    "intent": "x",
    "summary_en": "s",
    "runway_in_use": None,
    "wind": None,
    "qnh": None,
    "airport_ops": None,
    "confidence": "high",
}
MESSAGE_KEYS = ("reply_to", "intent", "summary_en")


class FakeChat:
    """Returns queued answers and records the prompts it was given. An answer is either a full clip structure
    ({"transmissions": [...]}) or a shorthand for ONE message: BASE fields, plus `state` and the update fields
    (schema.UPDATE_KEYS) for one aircraft state update. The fake wraps the shorthand around all the pieces of the clip
    it is given (one transmission, one message, the update citing it)."""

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
            unknown = set(ans) - set(BASE) - {"state"} - set(schema.UPDATE_KEYS)
            assert not unknown, f"not in the LLM schema: {unknown}"
            a = BASE | ans
            pieces = re.findall(r"^\[p\d+[^\]]*\] (.*)$", prompt, re.M)
            role = "addressee" if a["speaker"] == "tower" else "sender"
            who = [{"callsign": a["callsign"], "role": role, "heard": None}] if a["callsign"] else []
            updates = (
                [
                    {"callsign": a["callsign"], "state": a["state"], "messages": [1], "confidence": a["confidence"]}
                    | {"reason": "r"}
                    | {k: a.get(k) for k in schema.UPDATE_KEYS}
                ]
                if a.get("state") and a["callsign"]
                else []
            )
            out = {
                "transmissions": [
                    {
                        "speaker": a["speaker"],
                        "confidence": a["confidence"],
                        "airport": {k: a[k] for k in schema.AIRPORT_KEYS},
                        "messages": [{"aircraft": who, "text": " ".join(pieces)} | {k: a[k] for k in MESSAGE_KEYS}],
                    }
                ],
                "aircraft_updates": updates,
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


class FakeAudio:
    """The speech-to-text API: answers with `text` (a string, or a function of the request) and records each request's
    keyword arguments (the uploaded file as `file`)."""

    def __init__(self, text: str | Callable[..., str] = "", pad: bool = False):
        self.text, self.pad, self.calls = text, pad, []
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        text = self.text(**kw) if callable(self.text) else self.text
        return SimpleNamespace(text=f"  {text}  " if self.pad else text)


def xpdr_log(tmp_path, cfg, aircraft, ts="2026-11-30T06:00:30+00:00"):
    from air_traffic_monitor import transponder

    transponder.log_burst({"ts": ts, "aircraft": aircraft}, cfg, tmp_path)


SR = 16000  # audio sample rate of the tests
FS = 240_000  # raw IQ sample rate of the tests
_rng = np.random.default_rng(1)


def noise(sec: float, amp: float = 0.002) -> np.ndarray:
    """Radio hiss: `sec` seconds of white noise at 16 kHz."""
    return (_rng.standard_normal(int(SR * sec)) * amp).astype(np.float32)


def voice(sec: float, amp: float = 0.1) -> np.ndarray:
    """A stand-in for speech: a 700 Hz tone over the hiss."""
    t = np.arange(int(SR * sec)) / SR
    return (amp * np.sin(2 * np.pi * 700 * t) + noise(sec)).astype(np.float32)


def am_iq(seconds, carrier_amp, tone=1000, depth=0.6, offset=2500, noise=0.002, seed=0):
    """Raw dongle IQ (cu8) of an AM carrier `offset` Hz off the tuned frequency, modulated by a tone."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(FS * seconds)) / FS
    env = carrier_amp * (1 + depth * np.sin(2 * np.pi * tone * t))
    x = env * np.exp(2j * np.pi * offset * t) + noise * (rng.standard_normal(len(t)) + 1j * rng.standard_normal(len(t)))
    u = np.empty(2 * len(t))
    u[0::2], u[1::2] = x.real, x.imag
    return np.clip(u * 127.5 + 127.5, 0, 255).astype(np.uint8).tobytes()


T0 = datetime(2026, 11, 30, 6, 0, tzinfo=UTC)


def message(minute, cs="CSN", dur=3.0):
    """A flat message record (schema.flat_records) `minute` minutes after T0, from `cs`."""
    return {
        "id": f"2026-11-30T06{minute:02d}00Z",
        "ts_utc": (T0 + timedelta(minutes=minute)).isoformat(),
        "ts_local": "",
        "duration_s": dur,
        "audio": f"data/audio/x/{minute}.wav",
        "text": "x",
        "speaker": "aircraft",
        "callsign": cs,
        "aircraft": [{"callsign": cs, "role": "sender"}],
        "reply_to": None,
        "intent": "i",
        "summary_en": "s",
        "position_point": "ARENA",
        "altitude_ft": None,
        "runway_in_use": None,
        "wind": None,
        "qnh": None,
        "airport_ops": None,
        "confidence": "high",
    }
