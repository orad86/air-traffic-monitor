"""Session-aware aerial picture.

Every transcribed clip goes to an LLM together with the *current state* (the transponder roster, airport status) and
the last few transmissions. The model splits the clip into transmissions and each transmission into messages for
the aircraft they concern (see schema.py: one tower burst can address several aircraft). Its answer is checked (the
message texts must hold exactly the words of the transcript), the callsigns are resolved against the transponder
roster, and the result is applied to the state per message. The transcript documents are appended to
data/log/YYYY-MM-DD.transcript.jsonl so the state can be rebuilt by replaying them (no LLM needed); older
YYYY-MM-DD.picture.jsonl files (one flat record per clip) are still read.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from . import aircraft as acft
from . import hebrew_numbers, phonetic, schema, transponder, waypoints
from .airport import GROUND_ZONES, Airport, load_points
from .config import ROOT
from .transcribe import llm_client, log_usage, usage_today

PHASES = [
    "parked",
    "taxiing",
    "holding",
    "takeoff",
    "departing",
    "circuit",
    "inbound",
    "landing",
    "airborne",
    "unknown",
]


POINTS = load_points()


def _nullable(t, enum=None):
    d = {"type": [t, "null"]}
    if enum:
        d["enum"] = enum + [None]
    return d


def _obj(props: dict) -> dict:
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


MESSAGE_SCHEMA = _obj(
    {
        "aircraft": {
            "type": "array",
            "items": _obj(
                {
                    "callsign": _nullable("string"),
                    "role": {"type": "string", "enum": list(schema.ROLES)},
                    "heard": _nullable("string"),
                }
            ),
        },
        "text": {"type": "string"},
        "reply_to": _nullable("string"),
        "intent": {"type": "string"},
        "summary_en": {"type": "string"},
    }
)

UPDATE_SCHEMA = _obj(
    {
        "callsign": {"type": "string"},
        "state": {"type": "string", "enum": list(acft.STATES)},
        "messages": {"type": "array", "items": {"type": "integer"}},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "reason": {"type": "string"},
        "runway": _nullable("string"),
        "clearance": _nullable("string"),
        "altitude_ft": _nullable("number"),
        "position_point": _nullable("string", list(POINTS)),
        "distance_nm": _nullable("number"),
        "circuit_side": _nullable("string", ["left", "right"]),
        "origin": _nullable("string"),
        "destination": _nullable("string"),
        "aircraft_type": _nullable("string"),
        "position_note": _nullable("string"),
    }
)

SCHEMA = _obj(
    {
        "transmissions": {
            "type": "array",
            "items": _obj(
                {
                    "speaker": {"type": "string", "enum": list(schema.SPEAKERS)},
                    "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                    "airport": _obj(
                        {
                            "runway_in_use": _nullable("string"),
                            "wind": _nullable("string"),
                            "qnh": _nullable("string"),
                            "airport_ops": _nullable("string"),
                        }
                    ),
                    "messages": {"type": "array", "items": MESSAGE_SCHEMA},
                }
            ),
        },
        "aircraft_updates": {"type": "array", "items": UPDATE_SCHEMA},
    }
)


def _knowledge() -> str:
    pts = "; ".join(f"{p['he']} / {p['en']} = {p['id']}" for p in POINTS.values())
    return (
        "AIRPORT KNOWLEDGE (AIP Herzlia, Oct 2025): elevation 121 ft; runway 10/28 (903 m); the circuit is NORTH of the "
        "runway at 800 ft: left-hand for runway 10, right-hand for runway 28. Herzlia CTR is GND-2000 ft. "
        "Entry/exit reporting points (Hebrew / English = code): "
        + pts
        + ". Coastal legs are flown at 800/1200/1600 ft. "
        "Bazra (בצרה) is the entry/exit point of the Herzliya CTR and is used constantly: 'at/over Bazra', 'inbound from Bazra' "
        "(מבצרה), 'outbound to Bazra'; an ATC call containing 'בצהריים' (at noon) is probably בצרה mis-heard. "
        "Departures north of Shfayim and to Ganei Am / Ben Gurion need real-time controller approval ('Pluto West' coordination); "
        "with no contact before Shfayim the pilot holds. Traffic joining from Bazra at 2000 ft may be told to descend to 1500 ft by "
        "the Beit Berl line. Common phrases: טראפיק = traffic call, מגדל = tower, מסלול = runway, הקפה = circuit, "
        "רוח = wind, ריתוק/המתנה = hold, נחיתה = landing, המראה = takeoff, מונית/הסעה = taxi.\n"
    )


SYSTEM = (
    _knowledge()
    + """You maintain the live air picture for Herzliya airport (LLHZ, runway 10/28, Israel) from radio \
transcripts of its tower frequency. Transcripts are machine-made from noisy Hebrew speech with English \
terms, so expect errors and fragments; use context to repair them.

Traffic is structured ATC phraseology between the Herzliya tower and VFR pilots: aircraft departing, arriving, \
taxiing and flying the circuit. The tower is the same voice most of the time; every pilot sounds different.

Conventions (from the local controllers/pilots):
- Callsigns are three phonetic letters, the last letters of the 4X- registration. Most start with C (Charlie, e.g. \
"Charlie Whiskey Kilo" = CWK), but D (Delta) and B (Bravo, helicopters) are common too, and A, O, H occur less often. They are \
often shortened to the LAST TWO letters ("Whiskey Kilo" = CWK): match short forms against ACTIVE AIRCRAFT.
- A call that BEGINS with a callsign can be the tower calling that aircraft or a pilot announcing itself. A call that \
ENDS with a callsign is mostly a pilot answering/reading back the tower.
- Wind given by the tower almost always comes with a takeoff or landing clearance (and usually the runway).
- The runways are 10 and 28, spoken "1-0"/"אחד אפס" and "2-8"/"שתיים שמונה". Numbers right after runway/מסלול are the \
runway, never wind or altitude. Wind sounds like "280 at 10" / "רוח 270 עשר".
- Circuit vocabulary: in the circuit "עם הרוח" ("with the wind") means DOWNWIND, not the weather wind; also בסיס = base, \
פיינל = final. "מספר אחד / number one" (or just "1") from the tower sequences the aircraft as number one in the circuit; \
the pilot reads it back with the short callsign ("1 SN" = number one, Sierra November).
- Hebrew radio words: קיבלתי = roger (received), חיובי/שלילי = affirm/negative, המתן = standby, תיקון = correction, \
"שומעים?" / "קריא חמש" = radio check / readability. Numbers are spoken digit by digit; thousands as a unit ("אלף מאתיים" = \
1200 ft). "לחץ" + four digits ("שתיים תשע שמונה שמונה") is the pressure setting (29.88 inHg): put it in qnh as heard.
- Standard altitudes: 800, 1200, 1600 and 2000 (שמונה מאות, אלף מאתיים, אלף שש מאות, אלפיים) are the normal CVFR \
altitudes in feet. When one of them is said it is an altitude (altitude_ft), never wind, QNH, heading or runway.
- One recording often holds several calls in a row from different speakers (pilot call, tower reply, pilot readback); \
describe the most informative one and mention the others in summary_en.
- ACTIVE AIRCRAFT lists the aircraft known to be around: those whose Mode S transponder was seen (entries with \
"transponder_s_ago", plus "status"/"altitude_ft"/"trend" while that sighting is recent) and those heard on the radio. The \
transponder is measured, not guessed: never contradict a recent status or altitude (a transponder at 900 ft is not taxiing; \
~800 ft level fits the circuit, climbing from low altitude a departure, descending an approach). Mode S gives NO position: \
place the aircraft from the words. The transponder is only SAMPLED (a few seconds a minute), so an aircraft can talk before \
it is seen: when the words clearly spell three letters (e.g. "Delta Alpha Victor" = DAV), use exactly those letters even \
if no listed aircraft has them, and never replace a clearly spelled callsign by a different listed one. Only a garbled or \
partial callsign (a wrong first letter, two letters) is matched to the listed aircraft it is close to.
- "RULE HINTS" in the input are computed by simple rules from the transcript and may be wrong; use them with the context.

You receive ONE recording (the NEW CLIP) as numbered PIECES: what the speech model heard, in time order, each piece cut at a \
pause. A piece can hold several calls, and one call can be spread over several pieces. You also get the current state and \
the recent transmissions so you can tell who is calling and what a reply refers to.

Split the clip into TRANSMISSIONS (one burst of one speaker: a pilot call, a tower call, a readback) and each transmission into \
MESSAGES (the part that concerns specific aircraft). One tower burst often gives a different instruction to several aircraft \
("CWC cleared to land 28, CSN number two, extend downwind"): make one message per aircraft's instruction. One message may \
name several aircraft when the instruction is for all of them ("CWC CSN report downwind").

Rules:
- text: copy the words VERBATIM. The "text" of all messages of all transmissions, concatenated in order, must contain exactly \
the words of all the pieces, in order: no word dropped, none added, none corrected, none reordered. Never fix a garbled word \
in text; put the correction in aircraft.callsign. Cut only between words. A transmission without any recognisable callsign \
still gets its words in a message (aircraft []).
- speaker (per transmission): "tower" for the controller/ground station, "aircraft" for a pilot, "unknown" if you cannot tell.
- aircraft (per message): every aircraft the message is from, to or about. role "sender" = the pilot who speaks (a pilot call \
is from its own aircraft); "addressee" = an aircraft the tower speaks to; "mentioned" = another aircraft that is only named \
(traffic information). callsign = the aircraft as 3 uppercase letters, the last letters of a 4X- registration (phonetic \
"Charlie Sierra November"/"צ'רלי סיירה נובמבר" -> "CSN"); if it matches an aircraft in ACTIVE AIRCRAFT (even with garbled \
letters, same flight, tower reply to its last call) use EXACTLY that aircraft's callsign; null when you cannot tell; never \
invent one. heard = the callsign words as they appear in the text, or null.
- reply_to: label of the earlier message this one answers (the [label] in RECENT TRANSMISSIONS), else null.
- intent: short English phrase (inbound, request taxi, ready for departure, cleared takeoff, report downwind, readback, landing \
clearance, runway vacated, ...). summary_en: one English sentence.
- airport (per transmission, not per message): runway_in_use only when the tower states the runway in use or active runway/\
landing direction, or a pilot is clearly told to land/depart on it; wind and qnh only if stated (e.g. "280/10", "1014"); \
airport_ops: ramp, taxiway, holding point, vehicles, closures, sweeper, parachute/helicopter activity, or other airport \
operations mentioned. Null when not stated. Wind and QNH said in a transmission belong here even when a clearance carries them.
- confidence (per transmission): how sure you are of callsigns and meaning. If the words are fragmentary or do not make \
aviation sense, say so in summary_en, set confidence "low" and do not invent clearances, positions or altitudes \
that the words do not support.
- aircraft_updates: one entry for EACH aircraft that sends or receives a message in this clip (not for "mentioned" ones): its STATE \
after the clip. States: parked; taxiing; holding (at the holding point, waiting); lined_up (on the runway, ready); taking_off (rolling or \
just rotated); rollout (after touchdown, on the runway); climbing; level (flying level in the area); descending; inbound (towards the \
airport, e.g. from Bazra); outbound (leaving); overhead; crosswind; downwind; base; final; landing (touching down); unknown.
  Every aircraft in ACTIVE AIRCRAFT shows its current state, how long ago it was established, its last messages and its transponder \
(status airborne/ground, altitude, trend). Decide the new state from ALL of that, never from the words alone:
  - An aircraft changes state gradually and cannot jump. From final it goes to landing, rollout and taxiing, or climbing on a go-around; \
it does not become downwind or holding. It cannot be in the circuit seconds after takeoff, nor holding seconds after downwind. The longer \
ago its last state, the more it may have changed; after a few minutes of silence anything is possible. "probably_now" says where it most \
likely went since (an aircraft on final 3 minutes ago has landed): do not re-assert the old state unless the words say so; when the words \
say nothing about where it is, keep the state with confidence "low".
  - The transponder is measured, not guessed: status ground means a ground state (parked, taxiing, holding, lined_up, rollout, or taking_off/\
landing); status airborne an airborne one. Altitude and trend tell climbing, level or descending.
  - A message says what the aircraft does or is told to do ("cleared for takeoff": it is lined_up or taking_off; "report downwind": it is \
joining the circuit). If that cannot be true for this aircraft given its state, the callsign was probably misheard: attribute the message \
to the aircraft it fits, or keep the current state and set confidence "low".
  - Where the aircraft IS versus where it goes or where its traffic is. "number two, traffic ahead of you on final" ("מספר שתיים, לפניך \
בפיינל"): the TRAFFIC is on final; this aircraft is behind it, on downwind or base, never on final. "number two behind traffic on base": it \
is on downwind. "report downwind/base/final", "join downwind", "to base 28", "descend to 1200 for base", "make left circuit": instructions or \
intentions, the aircraft is NOT there yet (still on the leg before, climbing, or inbound). Only a pilot report ("downwind", "on base", \
"final 28") or a tower statement about the aircraft itself ("you are on final") places it on that leg. "extend downwind": downwind. \
"cleared to land" / "continue approach" without a leg: keep its current leg, or the next one if it was told to report it.
  - confidence: "high" when the words and the transponder agree, "medium" when only the words say it, "low" when they conflict or it is a \
guess. reason: one short sentence. messages: the numbers (1 = the first message of the clip, counting in order over all transmissions) of the \
messages that are your evidence. callsign: exactly as in the aircraft list of those messages.
  - runway (10 or 28; the old numbers 11/29 mean 10/28), clearance (only one given or read back IN THIS CLIP: "cleared to land 28", "hold \
short", "number two", ...; never copy the clearance shown in ACTIVE AIRCRAFT), altitude_ft (feet; a \
pilot may say "one thousand"), position_point (the reporting point code the aircraft is at, over, abeam or reports), distance_nm, \
circuit_side, origin, destination, aircraft_type, position_note: only what the messages say about THIS aircraft; null otherwise.
Answer only with the JSON object."""
)


def norm_callsign(s) -> str | None:
    if not s:
        return None
    t = re.sub(r"[^A-Z0-9]", "", str(s).upper())
    if t.startswith("4X") and len(t) > 2:
        t = t[2:]
    return t or None


def label(rid: str) -> str:
    """Short id of a message in the prompt: 094451 for a clip, 094451.1.2 for message 2 of transmission 1."""
    clip, _, rest = rid.partition(".")
    return clip[-7:-1] + (f".{rest}" if rest else "")


def _parse(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


class Tracker:
    def __init__(self, cfg: dict, root: Path = ROOT, xpdr_root: Path | None = None):
        self.cfg, self.root = cfg, root
        self.xpdr_root = xpdr_root or root  # where the transponder log lives (a replay's temp root has none)
        self.ap = Airport(cfg["airport"])
        self.lock = threading.RLock()
        self.version = 0
        self.clock = lambda: datetime.now(UTC)  # replaced by a simulated clock in replay mode
        self.replay: Callable[[], dict] | None = None  # the replay's status(), set by replay.Replay
        self.aircraft: dict[str, dict] = {}
        self.airport = {"runway_in_use": None, "runway_ts": None, "wind": None, "qnh": None, "ops": []}
        self.feed: deque[dict] = deque(maxlen=400)
        self._load()

    def reset(self) -> None:
        """Forget everything (used when a replay restarts)."""
        with self.lock:
            self.aircraft.clear()
            self.feed.clear()
            self.airport.update(runway_in_use=None, runway_ts=None, wind=None, qnh=None, ops=[])
            self.version += 1

    def traffic(self, ts: datetime) -> list[dict]:
        """Transponder traffic heard in the minutes before ts (see transponder.traffic_at)."""
        return transponder.traffic_at(ts, self.cfg, self.xpdr_root)

    def roster(self, ts: datetime, memory: bool = False) -> tuple[list[dict], bool]:
        """(roster, covered): the transponder roster at ts (aircraft with a callsign seen in the last window_s, or memory_s
        with memory=True), and whether a burst ran recently. The roster CONFIRMS aircraft (who, how high, air or ground);
        it is a sample, so an aircraft missing from it may still be on the frequency."""
        xp = self.cfg.get("transponder", {})
        return transponder.roster_at(ts, self.cfg, self.xpdr_root, xp.get("memory_s", 1800) if memory else None)

    def _known(self, now: datetime) -> tuple[dict, dict, list[dict], bool]:
        """(radio, near, roster, covered). radio: aircraft heard on the radio in the last active_min; near: callsigns the
        transponder saw in the last memory_s that were not heard on the radio. Both map callsign -> number of calls.
        roster: the transponder roster over memory_s (for matching callsigns)."""
        roster, covered = self.roster(now, memory=True)
        horizon = now - timedelta(minutes=self.cfg["picture"]["active_min"])
        radio = {
            k: len(v["history"])
            for k, v in self.aircraft.items()
            if v.get("last_seen") and _parse(v["last_seen"]) >= horizon
        }
        return radio, {c: 0 for c in transponder.callsigns(roster) if c not in radio}, roster, covered

    def correction_context(self, minutes: int = 30) -> dict:
        """What the correction step should know: the callsigns around (the transponder roster when it is the baseline),
        transponder traffic, last few calls."""
        with self.lock:
            now = self.clock()
            active = [
                a
                for a in self.aircraft.values()
                if a.get("last_seen") and (now - _parse(a["last_seen"])).total_seconds() < minutes * 60
            ]
            known = [a["callsign"] for a in sorted(active, key=lambda a: -len(a.get("history", [])))][:6]
            recent = [f["text"] for f in self.feed if f.get("confidence") != "low" and f.get("text")][-4:]
        traffic = self.traffic(now)
        roster, _ = self.roster(now, memory=True)
        near = transponder.callsigns(roster)
        known = known + [c for c in near if c not in known][:6]
        return {"known": known, "recent": recent, "traffic": traffic, "traffic_callsigns": near}

    # ---- persistence ----------------------------------------------------
    def _log_dir(self) -> Path:
        return self.root / self.cfg["storage"]["log_dir"]

    def _load(self) -> None:
        """Replay the logs: per day the old flat picture rows first, then the transcript documents."""
        d = self._log_dir()
        days = sorted(
            {p.name[:10] for p in [*d.glob("????-??-??.picture.jsonl"), *d.glob("????-??-??.transcript.jsonl")]}
        )
        for day in days:
            for rec in self.stored_records(day):
                self._apply(rec)

    def stored_records(self, day: str) -> list[dict]:
        """The applied records of a day, oldest first: old flat rows, then one flat record per message of each transcript."""
        out = []
        old, new = self._log_dir() / f"{day}.picture.jsonl", self._log_dir() / f"{day}.transcript.jsonl"
        if old.exists():
            out += [json.loads(line) for line in old.read_text(encoding="utf-8").splitlines() if line]
        if new.exists():
            for line in new.read_text(encoding="utf-8").splitlines():
                if line:
                    out += schema.flat_records(json.loads(line))
        return out

    # ---- state update (pure, no LLM) ------------------------------------
    FEED_KEYS = (
        "id",
        "ts_utc",
        "ts_local",
        "duration_s",
        "audio",
        "audio_start_s",
        "audio_end_s",
        "text",
        "speaker",
        "reply_to",
        "intent",
        "summary_en",
        "confidence",
    )

    def _feed_entry(self, rec: dict, cs: str | None) -> dict:
        """A line of the log: one message. `aircraft` lists who it concerns (sender/addressee) so an aircraft's thread holds
        exactly its own messages, even when one burst was addressed to several aircraft."""
        who = [
            {"callsign": norm_callsign(a["callsign"]), "role": a["role"]}
            for a in rec.get("aircraft") or []
            if a.get("callsign") and a.get("role") in ("sender", "addressee")
        ]
        return {k: rec.get(k) for k in self.FEED_KEYS} | {
            "callsign": cs,
            "aircraft": who or ([{"callsign": cs, "role": "sender"}] if cs else []),
        }

    def _apply(self, rec: dict) -> None:
        """Apply one message: airport facts, then its facts to every aircraft it is from or to. `rec` is a flat record
        (schema.flat_records, or an old picture row)."""
        with self.lock:
            ts = rec["ts_utc"]
            cs = norm_callsign(rec.get("callsign"))
            if rec.get("confidence") == "low":
                # Unreliable transcript: keep it in the feed but let it change nothing in the picture.
                self.feed.append(self._feed_entry(rec, cs if cs in self.aircraft else None))
                self.version += 1
                return
            rid = self.ap.norm_runway(rec.get("runway_in_use"))
            if rid:
                self.airport["runway_in_use"], self.airport["runway_ts"] = rid, ts
            for k in ("wind", "qnh"):
                if rec.get(k):
                    self.airport[k] = rec[k]
            if rec.get("airport_ops"):
                self.airport["ops"] = (self.airport["ops"] + [{"ts": ts, "id": rec["id"], "text": rec["airport_ops"]}])[
                    -30:
                ]

            targets: list[tuple[str, dict | None]] = []
            for a in rec.get("aircraft") or []:
                c = norm_callsign(a.get("callsign"))
                if c and a.get("role") in ("sender", "addressee") and c not in [t[0] for t in targets]:
                    targets.append((c, a.get("xpdr")))
            if not rec.get("aircraft") and cs:  # an old flat row: one aircraft
                targets = [(cs, rec.get("xpdr"))]
            for c, x in targets:
                self._update_aircraft(c, rec, x, ts, rid)
            changes = []
            for u in rec.get("updates") or []:  # state proposals (rows from before aircraft states have none)
                if c := norm_callsign(u.get("callsign")):
                    self._apply_state(c, u, rec, ts, rid)
                    ac = self.aircraft[c]
                    changes.append(
                        {
                            "callsign": c,
                            "state": ac["state"],
                            "confidence": ac["state_conf"],
                            "flag": (ac.get("flags") or [None])[0],
                        }
                    )

            entry = self._feed_entry(rec, cs)
            if changes:
                entry["states"] = changes  # the state change this message caused: shown under it in the radio log
            self.feed.append(entry)
            self.version += 1

    def _apply_state(self, cs: str, u: dict, rec: dict, ts: str, rid: str | None) -> None:
        """Apply one state proposal: check it against the aircraft's previous state and the transponder, accept it (with low
        confidence and a flag when it is impossible), then place the aircraft. Replaying the log gives the same result."""
        ac = self.aircraft.setdefault(cs, {"callsign": cs, "history": []})
        state = u["state"]
        x = next(
            (
                a.get("xpdr")
                for a in rec.get("aircraft") or []
                if norm_callsign(a.get("callsign")) == cs and a.get("xpdr")
            ),
            rec.get("xpdr") if rec.get("callsign") == cs else None,
        )
        status = (x or {}).get("status") or (transponder.status(x) if x else None)
        prev, prev_ts = ac.get("state"), ac.get("state_ts")
        age = (_parse(ts) - _parse(prev_ts)).total_seconds() if prev_ts else None
        if state in ("descending", "level") and prev in acft.CIRCUIT and age is not None and age < acft.STALE_S:
            kept, _ = acft.project(prev, age)
            if kept in acft.CIRCUIT:
                # "continue approach" came back as descending, drawn 4 nm out on the extended final (CSN, 2026-12-01):
                # a descent in the circuit is a height change, the aircraft is still on its leg
                u = {**u, "state": kept, "reason": f"{state} in the circuit: still {kept}; {u.get('reason') or ''}"}
                state = kept
        ok, why = acft.validate(prev, age, state, status)
        conf = u.get("confidence") or "medium"
        if not ok:
            conf = "low"  # the history or the proposal is wrong; nothing silently jumps: keep it, say so
        ac["flags"] = [why] if why else []
        if not (
            state == prev and conf == "low" and prev_ts
        ):  # a vague "still final" is no new evidence: the state keeps aging
            ac["state_ts"] = ts
        if state != prev or not ac.get("leg_ts"):
            ac["leg_ts"] = ts  # when it entered this leg: a repeat does not restart the leg
        ac["state"], ac["state_conf"], ac["state_reason"] = state, conf, u.get("reason")
        ac["transitions"] = (
            ac.get("transitions", [])
            + [
                {
                    "ts": ts,
                    "from": prev,
                    "to": state,
                    "confidence": conf,
                    "valid": ok,
                    "why": why,
                    "evidence": rec["id"],
                }
            ]
        )[-30:]
        ac["phase"], zone = state, acft.STATE_ZONE.get(state)  # the dashboard reads phase / zone
        ac["zone"] = zone
        if zone is None:
            ac.pop("zone")
        ac["on_ground"] = state in acft.GROUND_ONLY or state == "taking_off"
        # a clearance lives while it fits the state (takeoff: until airborne; landing: until rollout; "number two": until it
        # lands), a new one replaces it; the model often copies the old one from the prompt, so it is checked as well
        new_clr = u.get("clearance")
        if new_clr and acft.clearance_fits(new_clr, state):
            ac["clearance"] = new_clr
        elif not acft.clearance_fits(ac.get("clearance"), state):
            ac.pop("clearance", None)
        n = acft.sequence_number(new_clr) if new_clr and acft.clearance_fits(new_clr, state) else None
        if n:  # "number two": its place in the landing sequence and the aircraft it follows
            ahead = self._ahead(cs, _parse(ts))
            ac["seq"], ac["seq_ts"] = n, ts
            ac["follows"] = (
                (ahead[n - 2] if len(ahead) >= n - 1 else None) if n > 1 else None
            )  # unknown aircraft ahead: no link
        elif not acft.clearance_fits("number", state):
            for k in ("seq", "seq_ts", "follows"):
                ac.pop(k, None)  # it landed or left the circuit: no longer in the sequence
        for k_src, k_dst in (
            ("origin", "origin"),
            ("destination", "destination"),
            ("aircraft_type", "aircraft_type"),
            ("position_note", "position_note"),
            ("circuit_side", "circuit_side"),
        ):
            if u.get(k_src) is not None:
                ac[k_dst] = u[k_src]
        ac["runway"] = self.ap.norm_runway(u.get("runway")) or ac.get("runway") or rid
        if u.get("altitude_ft") is not None:
            ac["altitude_ft"] = u["altitude_ft"]
        elif ac["on_ground"]:
            ac.pop("altitude_ft", None)
        pt = POINTS.get(u.get("position_point") or rec.get("position_point") or "")
        if pt:
            ac["lat"], ac["lon"], ac["pos_ts"], ac["position_label"] = pt["lat"], pt["lon"], ts, pt["en"]
            ac["point"] = u.get("position_point") or rec.get("position_point")
        elif zone:
            ac.pop("point", None)
            pos = self.ap.locate(
                zone,
                ac.get("runway") or self.airport["runway_in_use"],
                ac.get("circuit_side"),
                u.get("distance_nm"),
                0.0 if zone in ("crosswind", "downwind", "base", "final") and not u.get("distance_nm") else None,
            )
            if pos:
                ac["lat"], ac["lon"], ac["pos_ts"] = pos[0], pos[1], ts
                ac.pop("position_label", None)
        if x:  # measured facts last: altitude, ADS-B position, air/ground
            self._apply_xpdr(ac, x, u.get("altitude_ft"), ts)

    def _apply_xpdr(self, ac: dict, x: dict, said_alt, ts: str) -> None:
        """Measured transponder facts over the words: air/ground, altitude, ADS-B position."""
        ac["xpdr"] = x
        st = x.get("status") or transponder.status(x)
        if st:
            ac["on_ground"] = st == "ground"
        if st == "ground":
            ac.pop("altitude_ft", None)
        elif st == "airborne" and said_alt is None and x.get("alt_ft") is not None:
            ac["altitude_ft"] = x["alt_ft"]
        if x.get("lat") is not None:  # ADS-B aircraft: a real position
            ac["lat"], ac["lon"], ac["pos_ts"], ac["pos_src"] = x["lat"], x["lon"], ts, "adsb"
            ac.pop("position_label", None)

    def _update_aircraft(self, cs: str, rec: dict, x: dict | None, ts: str, rid: str | None) -> None:
        ac = self.aircraft.setdefault(cs, {"callsign": cs, "history": []})
        ac["last_seen"] = ts
        ac["intent"] = rec.get("intent")
        ac["history"] = (ac["history"] + [rec["id"]])[-60:]
        for k_src, k_dst in (
            ("phase", "phase"),
            ("zone", "zone"),
            ("position_point", "point"),
            ("altitude_ft", "altitude_ft"),
            ("origin", "origin"),
            ("destination", "destination"),
            ("aircraft_type", "aircraft_type"),
            ("position_note", "position_note"),
            ("circuit_side", "circuit_side"),
        ):
            if rec.get(k_src) is not None:
                ac[k_dst] = rec[k_src]
        run = self.ap.norm_runway(rec.get("runway")) or rid
        if run:
            ac["runway"] = run
        pt = POINTS.get(rec.get("position_point") or "")
        if pt:
            ac["lat"], ac["lon"], ac["pos_ts"] = pt["lat"], pt["lon"], ts
            ac["position_label"] = pt["en"]
        elif rec.get("zone"):
            ac.pop("position_label", None)
            pos = self.ap.locate(
                rec["zone"],
                ac.get("runway") or self.airport["runway_in_use"],
                rec.get("circuit_side") or ac.get("circuit_side"),
                rec.get("distance_nm"),
            )
            if pos:
                ac["lat"], ac["lon"], ac["pos_ts"] = pos[0], pos[1], ts
        ac["on_ground"] = (
            ac.get("zone") in GROUND_ZONES if ac.get("zone") else ac.get("phase") in ("parked", "taxiing", "holding")
        )
        if ac["on_ground"] and rec.get("altitude_ft") is None:
            ac.pop("altitude_ft", None)  # a stale airborne altitude must not stick to a parked/taxiing aircraft
        if x:  # the transponder is the baseline: measured facts beat words, applied last
            self._apply_xpdr(ac, x, rec.get("altitude_ft"), ts)

    # ---- LLM -------------------------------------------------------------
    def _state_view(self, ac: dict, now: datetime) -> dict:
        """What the model needs to decide an aircraft's next state: its current state and how old it is, the last transitions
        and what was said to or by it recently."""
        if not ac.get("state"):
            return {}
        cs = ac["callsign"]
        recent = [f for f in self.feed if any(a.get("callsign") == cs for a in f.get("aircraft") or [])][-3:]
        age = (now - _parse(ac["state_ts"])).total_seconds()
        projected, _ = acft.project(ac["state"], age)
        view = {
            "state": ac["state"],
            "state_s_ago": int(age),
            "probably_now": projected if projected != ac["state"] else None,
            "state_confidence": ac.get("state_conf"),
            "clearance": ac.get("clearance"),
            "runway": ac.get("runway"),
            "sequence": self._sequence_view(ac, now),
            "last_states": [
                f"{t['to']} ({int((now - _parse(t['ts'])).total_seconds())} s ago)"
                for t in ac.get("transitions", [])[-3:]
            ],
            "last_messages": [f"{f['speaker']}: {f['text'][:70]}" for f in recent],
        }
        return {k: v for k, v in view.items() if v is not None and v != []}

    def _sequence_view(self, ac: dict, now: datetime) -> str | None:
        if not ac.get("seq"):
            return None
        lead = self.aircraft.get(ac.get("follows") or "")
        if lead is None:
            return f"number {ac['seq']}"
        if self._rank(lead, now) is not None:
            return f"number {ac['seq']} behind {lead['callsign']}"
        return f"number {max(1, ac['seq'] - 1)} ({lead['callsign']}, which was ahead, has landed)"

    def _active_entry(self, r: dict, now: datetime) -> dict:
        """One roster aircraft for the prompt: transponder facts, plus its state and what was said on the radio if it was heard."""
        ac = self.aircraft.get(r["callsign"]) or {}
        d = {
            "callsign": r["callsign"],
            "type": r.get("type"),
            "status": r.get("status"),
            "altitude_ft": r.get("alt_ft"),
            "trend": r.get("trend"),
            "transponder_s_ago": r["age_s"],
        }
        if ac.get("last_seen"):
            d |= {
                "radio_seen_s_ago": int((now - _parse(ac["last_seen"])).total_seconds()),
                "phase": ac.get("phase"),
                "zone": ac.get("zone"),
                "point": ac.get("point"),
                "runway": ac.get("runway"),
                "from": ac.get("origin"),
                "to": ac.get("destination"),
                "last_intent": ac.get("intent"),
            }
            d |= self._state_view(ac, now)
        return {k: v for k, v in d.items() if v is not None and v != [] and v != {}}

    def _context(self, row: dict, pieces: list[dict]) -> str:
        now = _parse(row["ts_utc"])
        pc = self.cfg["picture"]
        horizon = now - timedelta(minutes=pc["active_min"])
        radio, near, roster, covered = self._known(now)
        with self.lock:
            active = [self._active_entry(r, now) for r in roster]
            on_roster = {r["callsign"] for r in roster}
            for ac in self.aircraft.values():
                if ac["callsign"] not in on_roster and ac.get("last_seen") and _parse(ac["last_seen"]) >= horizon:
                    age = int((now - _parse(ac["last_seen"])).total_seconds())
                    active.append(
                        {
                            k: v
                            for k, v in {
                                "callsign": ac["callsign"],
                                "transponder": "not seen yet" if covered else None,
                                "radio_seen_s_ago": age,
                                "phase": ac.get("phase"),
                                "zone": ac.get("zone"),
                                "point": ac.get("point"),
                                "runway": ac.get("runway"),
                                "altitude_ft": ac.get("altitude_ft"),
                                "from": ac.get("origin"),
                                "to": ac.get("destination"),
                                "type": ac.get("aircraft_type"),
                                "last_intent": ac.get("intent"),
                            }.items()
                            if v is not None
                        }
                        | self._state_view(ac, now)
                    )
            a = self.airport
            airport = {
                k: v
                for k, v in {
                    "runway_in_use": a["runway_in_use"],
                    "wind": a["wind"],
                    "qnh": a["qnh"],
                    "recent_ops": [o["text"] for o in a["ops"][-5:]],
                }.items()
                if v
            }
            recent = list(self.feed)[-pc["recent_tx"] :]
        lines, prev = [], None
        for f in recent:
            t = _parse(f["ts_utc"]).astimezone()
            gap = f"+{int((_parse(f['ts_utc']) - prev).total_seconds())}s" if prev else ""
            prev = _parse(f["ts_utc"])
            names = "/".join(a["callsign"] for a in f.get("aircraft") or [] if a.get("callsign")) or f.get("callsign")
            who = f["speaker"] + (f" {names}" if names else "")
            lines.append(f"[{label(f['id'])}] {t:%H:%M:%S} {gap} {who}: {f['text']}")
        gap_new = f" ({int((now - prev).total_seconds())}s after previous)" if prev else ""
        t_new = now.astimezone()
        known = radio | near
        xp = (
            "" if roster else transponder.prompt_line(self.traffic(now))
        )  # the roster entries already carry the transponder facts
        text = " ".join(p["text"] for p in pieces)
        hint = phonetic.hints(text, known)
        wp = waypoints.hints(text)
        alts = sorted(set(hebrew_numbers.altitudes(text)))
        listing = "\n".join(
            (f"[p{i}  {p['start_s']:.1f}-{p['end_s']:.1f} s] " if "start_s" in p else f"[p{i}] ") + p["text"]
            for i, p in enumerate(pieces, 1)
        )
        return (
            f"AIRPORT STATE: {json.dumps(airport, ensure_ascii=False)}\n"
            f"ACTIVE AIRCRAFT: {json.dumps(active, ensure_ascii=False)}\n"
            + (xp + "\n" if xp else "")
            + "RECENT TRANSMISSIONS (oldest first):\n"
            + ("\n".join(lines) or "(none)")
            + f"\n\nNEW CLIP [{label(row['id'])}] {t_new:%H:%M:%S}{gap_new}; PIECES in time order:\n{listing}"
            + (f"\nRULE HINTS (callsign candidates): {hint}" if hint else "")
            + (f"\nRULE HINTS (reporting points mentioned): {wp}" if wp else "")
            + (f"\nRULE HINTS (standard altitudes mentioned, in feet): {', '.join(map(str, alts))}" if alts else "")
        )

    def extract(self, context: str, api=None) -> dict:
        api = api or llm_client(self.cfg)
        model = (
            "local"
            if self.cfg["picture"].get("backend") == "llama-server"
            else os.environ.get("EXTRACT_MODEL", "gpt-5.4-mini")
        )
        r = api.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": context}],
            response_format={"type": "json_schema", "json_schema": {"name": "clip", "strict": True, "schema": SCHEMA}},
        )
        u = getattr(r, "usage", None)
        log_usage("picture", model, tokens=getattr(u, "total_tokens", None))
        return json.loads(r.choices[0].message.content)

    def _resolve_aircraft(
        self, a: dict, text: str, radio: dict, near: dict, roster: list[dict], covered: bool = False
    ) -> dict:
        """One aircraft of a message, checked against what is known (heard on the radio, or seen by the transponder):
        - the callsign must be supported by the words (the model must not guess from context);
        - a CLEAN callsign (3 letters spelled in the words, starting with a local first letter) is kept as it is, even when
          nobody knows it yet: the transponder bursts only sample the traffic, so it is a new aircraft, not a mis-hearing,
          and it is never re-assigned to a different known aircraft one letter away;
        - a weak one (garbled first letter, a short form) is snapped to the one known callsign it is close to, else dropped.
        `confirmed` says whether the transponder has seen the aircraft."""
        role = a.get("role") if a.get("role") in schema.ROLES else "mentioned"
        raw = norm_callsign(a.get("callsign"))
        known = radio | near
        cs = raw
        spelled = phonetic.spelled(text)
        if cs and spelled and not phonetic.supported(cs, text):
            cs = None  # the words spell a different callsign: the model is guessing from context ("Kilo November, cleared
            # for takeoff" is not the aircraft that happens to be at the holding point)
        elif cs in near and not phonetic.supported(cs, text):
            cs = None  # on the roster but never heard on the radio, and the words do not support it: do not snap to it
        cs = phonetic.validate(cs, text, known)
        if cs is None and role != "mentioned":
            cs = phonetic.fallback(text, known)
        if cs and len(cs) == 3 and cs not in spelled:
            near_runs = [
                h
                for h in spelled
                if len(h) == 3 and h[0] in phonetic.CALLSIGN_FIRST and sum(x != y for x, y in zip(h, cs)) == 1
            ]
            if len(near_runs) == 1:
                cs = near_runs[
                    0
                ]  # the words clearly spell "CDK": that is the aircraft, not the known CDJ one letter away
        if cs and len(cs) == 2:  # a short form: expand it when exactly one known aircraft ends so
            ext = [k for k in known if k.endswith(cs)]
            cs = ext[0] if len(ext) == 1 else cs
        elif cs and len(cs) < 2:
            cs = None  # a lone letter ("Charlie") is not a callsign
        heard, match = a.get("heard"), "exact"
        if cs and not spelled:
            match = "context"  # no callsign in the words (a short reply): linked to the aircraft by context
        elif cs and cs not in spelled and cs in known:
            match = "snapped"  # one letter off what was said (a close call), e.g. spoken CYU -> CAU
        clean = bool(cs) and len(cs) == 3 and cs[0] in phonetic.CALLSIGN_FIRST and cs in spelled
        if cs and cs not in known and not clean:
            heard = heard or cs
            cs = phonetic.closest(cs, list(known))
            match = "snapped" if cs else "none"
        elif cs:
            letters = [c.letters for c in phonetic.candidates(text)]
            if cs not in letters and any(len(c) == 2 and cs.endswith(c) for c in letters):
                match = "short_form"
        else:
            match = "none"
        out = {"callsign": cs, "role": role, "heard": heard, "match": match}
        x = transponder.match(roster, cs) if cs else None
        if cs:
            out["confirmed"] = bool(x)
        if x and role != "mentioned":
            keys = (
                ("age_s", "stale")
                if x.get("stale")
                else ("alt_ft", "trend", "on_ground", "status", "lat", "lon", "dist_nm", "age_s")
            )
            out["xpdr"] = {k: x[k] for k in keys if x.get(k) is not None}
        return out

    def _finish(self, transmissions: list[dict], pieces: list[dict], row: dict, ctx: tuple) -> None:
        """Checked-and-complete the model's transmissions: resolved aircraft, fallbacks for position/altitude, numbering, audio ranges."""
        radio, near, roster, covered = ctx
        for n, t in enumerate(transmissions, 1):
            t["n"] = n
            t["airport"] = {k: (t.get("airport") or {}).get(k) for k in schema.AIRPORT_KEYS}
            for m in t["messages"]:
                seen, ac = set(), []
                for a in m.get("aircraft") or []:
                    r = self._resolve_aircraft(a, m["text"], radio, near, roster, covered)
                    if (r["callsign"], r["role"]) not in seen:
                        seen.add((r["callsign"], r["role"]))
                        ac.append(r)
                if (
                    not ac and t.get("speaker") != "unknown"
                ):  # the model named nobody: one clearly spelled callsign still counts
                    cs = phonetic.fallback(m["text"], radio | near)
                    if cs:
                        role = "sender" if t.get("speaker") == "aircraft" else "addressee"
                        ac.append(
                            self._resolve_aircraft(
                                {"callsign": cs, "role": role}, m["text"], radio, near, roster, covered
                            )
                        )
                m["aircraft"] = ac
                if not m.get("position_point"):
                    m["position_point"] = waypoints.fallback(
                        m["text"]
                    )  # an unambiguous spelled point the LLM left blank
                if m.get("altitude_ft") is None:
                    alts = set(hebrew_numbers.altitudes(m["text"]))
                    if len(alts) == 1:  # exactly one standard altitude was said
                        m["altitude_ft"] = float(alts.pop())
        timed = (
            pieces
            if all("start_s" in p for p in pieces)
            else [
                {
                    "start_s": 0.0,
                    "end_s": float(row.get("duration_s") or 0),
                    "text": " ".join(p["text"] for p in pieces),
                }
            ]
        )
        schema.locate(timed, transmissions, float(row.get("duration_s") or 0))

    @staticmethod
    def _resolve_updates(raw: list[dict], transmissions: list[dict]) -> list[dict]:
        """Keep the state proposals that belong to an aircraft this clip really concerns (sender or addressee after the callsign
        checks): a proposal for a callsign that did not survive them is a mis-hearing: moved to the nearest concerned aircraft
        (one letter off) or dropped. One update per aircraft: the last one wins, but a snapped proposal never replaces
        the aircraft's own one."""
        concerned = {
            a["callsign"]
            for t in transmissions
            for m in t["messages"]
            for a in m["aircraft"]
            if a["callsign"] and a["role"] in ("sender", "addressee")
        }
        msgs = [m for t in transmissions for m in t["messages"]]
        n_msgs = len(msgs)
        out: dict[str, dict] = {}
        own: set[str] = set()  # aircraft that got a proposal under their own callsign
        for u in raw:
            cs = norm_callsign(u.get("callsign"))
            snapped = cs not in concerned
            if snapped:
                cs = phonetic.closest(cs, list(concerned)) if cs else None
            if not cs or u.get("state") not in acft.STATES or (snapped and cs in own):
                continue
            if not snapped:
                own.add(cs)
            u = {**u, "callsign": cs, "messages": [k for k in u.get("messages") or [] if 1 <= k <= n_msgs]}
            texts = [msgs[k - 1]["text"] for k in u["messages"]] or [
                m["text"] for m in msgs if any(a["callsign"] == cs for a in m["aircraft"])
            ]
            ahead = next((leg for tx in texts if (leg := acft.sequenced_behind(tx))), None)
            if ahead and (fix := acft.behind(ahead, u["state"])):
                # "number two, traffic ahead of you on final": the traffic is on final, this aircraft one leg behind it
                u = {
                    **u,
                    "state": fix,
                    "reason": f"sequenced behind traffic on {ahead} (model said {u['state']}); {u.get('reason') or ''}",
                }
            if u.get("circuit_side") and not acft.side_said(u["circuit_side"], texts):
                u = {**u, "circuit_side": None}  # not said: the airport's default side
            out[cs] = u
        return list(out.values())

    @staticmethod
    def _fallback(pieces: list[dict]) -> list[dict]:
        """The model's answer did not match the transcript (or failed): keep every piece as its own message, no aircraft,
        low confidence (shown in the log, changes nothing in the picture). Words are never lost."""
        return [
            {
                "speaker": "unknown",
                "confidence": "low",
                "airport": {},
                "messages": [
                    {
                        "aircraft": [],
                        "text": p["text"],
                        "intent": "unclear",
                        "summary_en": "Raw transcript (not analysed)",
                    }
                ],
            }
            for p in pieces
        ]

    def ingest(self, row: dict, api=None) -> list[dict]:
        """Analyse one transcribed clip: split it into transmissions and messages, update the picture, log the transcript
        document. Returns the flat records that were applied (one per message)."""
        pieces = schema.pieces_of(row)
        if not pieces:
            return []
        texts = [p["text"] for p in pieces]
        ctx = self._known(_parse(row["ts_utc"]))
        context = self._context(row, pieces)  # outside the try: a bug here must fail loudly, not become the fallback
        trs, structure, out_updates = None, "llm", []
        for _ in range(2):  # the model must reproduce the words exactly; one retry
            try:
                answer = self.extract(context, api)
                got = [t for t in answer.get("transmissions") or [] if t.get("messages")]
            except Exception as err:  # API/JSON failure: fall through to the fallback
                log_usage("picture_error", "-", error=str(err)[:200])
                continue
            if got and schema.partition_ok(texts, got):
                trs, out_updates = got, answer.get("aircraft_updates") or []
                break
        if trs is None:
            trs, structure = self._fallback(pieces), "fallback"
            for t in trs:
                t["airport"] = {}
        raw_updates = [] if structure == "fallback" else (out_updates or [])
        self._finish(trs, pieces, row, ctx)
        updates = self._resolve_updates(raw_updates, trs)
        doc = {
            "schema_version": schema.SCHEMA_VERSION,
            "clip": row["id"],
            "ts_utc": row["ts_utc"],
            "ts_local": row["ts_local"],
            "duration_s": row.get("duration_s"),
            "audio": row["audio"],
            "structure": structure,
            "incomplete": row.get("incomplete", 0),
            "pieces": pieces,
            "transmissions": trs,
            "aircraft_updates": updates,
        }
        path = self._log_dir() / f"{row['id'][:10]}.transcript.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
        flat = schema.flat_records(doc)
        for rec in flat:
            self._apply(rec)
        return flat

    # ---- view -------------------------------------------------------------
    def _view(self, now: datetime) -> list[dict]:
        """The aircraft list: everyone with evidence in the last window_s (heard on the radio or seen by the transponder),
        radio facts and transponder facts merged. Each aircraft is shown as it most likely is NOW: its state is projected
        forward when nothing was heard (aircraft.project: downwind -> base -> final -> landing ...; unknown when stale),
        then checked against a recent transponder sighting (aircraft.infer: said holding, now airborne)."""
        roster, covered = self.roster(now)
        show_s = self.cfg.get("transponder", {}).get("window_s", 900)
        out: dict[str, dict] = {}
        for cs, a in self.aircraft.items():
            if a.get("last_seen") and (now - _parse(a["last_seen"])).total_seconds() <= show_s:
                out[cs] = dict(a) | {"heard_radio": True, "confirmed": False}
        by_cs = {r["callsign"]: r for r in roster}
        for cs, r in by_cs.items():
            ac = out.get(cs) or dict(self.aircraft.get(cs) or {"callsign": cs, "history": []})
            ac["heard_radio"] = bool(ac.get("history")) and cs in out
            ac["confirmed"] = True
            seen = now - timedelta(seconds=r["age_s"])
            if not ac["heard_radio"] or not ac.get("last_seen") or seen > _parse(ac["last_seen"]):
                ac["last_seen"] = seen.isoformat(timespec="seconds")
            out[cs] = ac
        shown = []
        for cs, ac in out.items():
            self._project(ac, now)
            if cs in by_cs:
                self._merge_xpdr(ac, by_cs[cs], now)
            elif (
                covered and len(ac.get("history") or []) < 2
            ):  # heard once, bursts running, never seen: maybe a mis-hearing,
                ac["state_conf"] = "low"  # listed but not drawn
                ac["flags"] = [*ac.get("flags", []), "heard once, no transponder seen"]
                for k in ("lat", "lon", "pos_ts", "zone", "point", "position_label"):
                    ac.pop(k, None)
            radio = self.aircraft.get(cs, {}).get("last_seen")
            if (
                cs not in by_cs
                and ac.get("phase") in (None, "unknown")
                and radio
                and (now - _parse(radio)).total_seconds() >= acft.STALE_S
            ):
                continue  # never seen by the transponder and nothing heard for STALE_S: off the list
            shown.append(ac)
        self._sequence(shown)
        for ac in shown:
            ac.pop("_rank", None)
        return sorted(shown, key=lambda a: _parse(a["last_seen"]), reverse=True)

    @staticmethod
    def _leg(ac: dict, now: datetime) -> tuple[str | None, float | None]:
        """(state now, progress along its leg) from the stored state: a confirmed leg keeps moving from when the aircraft
        entered it (leg_ts), so a repeated "final" does not put it back at the start of final."""
        age = (now - _parse(ac["state_ts"])).total_seconds()
        st, frac = acft.leg_progress(ac["state"], age)
        if st == ac["state"] and frac is not None and ac.get("leg_ts"):
            in_leg = (_parse(ac["state_ts"]) - _parse(ac["leg_ts"])).total_seconds() + age
            frac = min(0.95, max(frac, in_leg / acft.LEG_S[st]))
        return st, frac

    def _rank(self, ac: dict, now: datetime) -> float | None:
        if (
            not (ac.get("state") and ac.get("state_ts"))
            or (now - _parse(ac["state_ts"])).total_seconds() >= acft.STALE_S
        ):
            return None
        return acft.rank(*self._leg(ac, now))

    def _ahead(self, cs: str, now: datetime) -> list[str]:
        """The other aircraft in the circuit now, nearest to landing first: "number N" means the first N-1 of them land
        before cs, wherever the words put cs itself (they may put it too far along)."""
        out = [(r, c) for c, a in self.aircraft.items() if c != cs and (r := self._rank(a, now)) is not None]
        return [c for _, c in sorted(out, reverse=True)]

    def _sequence(self, shown: list[dict]) -> None:
        """The landing sequence on the map: an aircraft told "number two" follows the aircraft ahead of it. While that one is
        still in the circuit the follower is drawn behind it (it cannot overtake on the map); once it has landed the
        follower moves up: number two becomes number one."""
        by = {a["callsign"]: a for a in shown}
        for a in sorted(shown, key=lambda a: a.get("_rank") if a.get("_rank") is not None else -1, reverse=True):
            n = a.get("seq")
            if not n:
                continue
            if not acft.clearance_fits("number", a.get("phase")):
                continue
            lead = by.get(a.get("follows") or "")
            landed = a.get("follows") and (
                lead is None or lead.get("phase") in ("rollout", "taxiing", "parked", "unknown", None)
            )
            floor = acft.rank(a.get("state"), 0.0)  # where its own last report put it: never drawn behind that
            if lead is not None and lead.get("_rank") is not None and floor is not None and lead["_rank"] <= floor:
                lead = None  # the aircraft it "follows" is behind it: a wrong link
            if landed:
                n = max(1, n - 1)  # the aircraft ahead has landed: one place up
            a["sequence"] = f"number {n}" + (f" behind {lead['callsign']}" if lead is not None and not landed else "")
            if acft.sequence_number(a.get("clearance")):
                a.pop("clearance")  # the sequence line replaces a stale "number two"
            mine = a.get("_rank")
            if (
                lead is not None
                and not landed
                and lead.get("_rank") is not None
                and mine is not None
                and mine > lead["_rank"] - 0.5
            ):
                to = max(lead["_rank"] - 0.5, floor if floor is not None else 0.0)
                leg, frac = acft.from_rank(to)  # keep it behind the aircraft it follows
                pos = self.ap.locate(
                    acft.STATE_ZONE[leg],
                    a.get("runway") or self.airport["runway_in_use"],
                    a.get("circuit_side"),
                    None,
                    frac,
                )
                a["phase"], a["state_projected"], a["state_conf"], a["_rank"] = leg, leg, "low", to
                a["flags"] = [*a.get("flags", []), f"behind {lead['callsign']}"]
                if pos:
                    a["zone"], a["lat"], a["lon"] = acft.STATE_ZONE[leg], pos[0], pos[1]

    def _project(self, ac: dict, now: datetime) -> None:
        """Show the state the aircraft is most likely in now (see aircraft.project), with low confidence, and where on that
        state's leg it probably is: an aircraft on downwind moves along downwind over the time a downwind takes, then turns
        base, instead of standing on one point until the next message."""
        if not (ac.get("state") and ac.get("state_ts")):
            return
        age = (now - _parse(ac["state_ts"])).total_seconds()
        shown, why = acft.project(ac["state"], age)
        if why:
            ac["state_projected"], ac["phase"], ac["state_conf"] = shown, shown, "low"
            ac["flags"] = [*ac.get("flags", []), why]
            for k in ("point", "position_label"):
                ac.pop(k, None)
            if not acft.clearance_fits(ac.get("clearance"), shown):
                ac.pop("clearance", None)
        if ac.get("point") or (not why and ac.get("pos_src") == "adsb"):
            return  # a reported point, or a measured position
        _, frac = self._leg(ac, now) if shown != "unknown" else (None, None)
        ac["_rank"] = acft.rank(shown, frac) if age < acft.STALE_S else None
        zone = acft.STATE_ZONE.get(shown)
        if frac is None and not why:
            return  # not a leg (parked, holding, level): stays where it was put
        pos = (
            self.ap.locate(zone, ac.get("runway") or self.airport["runway_in_use"], ac.get("circuit_side"), None, frac)
            if zone
            else None
        )
        if pos:
            ac["zone"], ac["lat"], ac["lon"] = zone, pos[0], pos[1]
            # dead reckoning along the expected path: the ring stays about 1 km instead of growing with the age of the words
            ac["pos_ts"] = max(_parse(ac["state_ts"]), now - timedelta(seconds=15)).isoformat()
            ac["on_ground"] = shown in acft.GROUND_ONLY
        else:  # unknown: do not draw it where it was minutes ago
            for k in ("zone", "lat", "lon", "pos_ts", "circuit_side"):
                ac.pop(k, None)

    def _merge_xpdr(self, ac: dict, r: dict, now: datetime) -> None:
        """Transponder facts over the radio's: altitude and air/ground while the sighting is recent, ADS-B position, type."""
        seen_at = now - timedelta(seconds=r["age_s"])
        seen = seen_at.isoformat(timespec="seconds")
        ac["xpdr"] = {
            k: r[k]
            for k in ("alt_ft", "trend", "on_ground", "status", "lat", "lon", "dist_nm", "age_s", "stale")
            if r.get(k) is not None
        }
        state = ac.get("state_projected") or ac.get("state")
        # an older sighting says nothing new (compared to the second, like the stored times)
        newer = not ac.get("state_ts") or int(seen_at.timestamp()) > int(_parse(ac["state_ts"]).timestamp())
        shown, why = acft.infer(state, r.get("status"), r.get("trend")) if state and newer else (state, None)
        if why:
            # Between messages the transponder moved the aircraft on: said holding, now airborne (it took off), or said
            # downwind, now on the ground (it landed). Show what the transponder implies, with low confidence, and do not
            # draw the position from the old words.
            ac["state_inferred"], ac["phase"], ac["state_conf"] = shown, shown, "low"
            ac["flags"] = [*ac.get("flags", []), why]
            for k in ("zone", "point", "lat", "lon", "pos_ts", "position_label", "circuit_side"):
                ac.pop(k, None)
            ac["radio_conflict"] = True
        elif not state and (
            (r.get("status") == "airborne" and ac.get("zone") in GROUND_ZONES)
            or (r.get("status") == "ground" and ac.get("zone") not in GROUND_ZONES and ac.get("zone") is not None)
        ):
            # what was last said (old rows without a state) contradicts the transponder now: do not draw it by the words
            for k in ("zone", "phase", "point", "lat", "lon", "pos_ts", "position_label", "circuit_side"):
                ac.pop(k, None)
            ac["radio_conflict"] = True
        if r.get("status"):
            ac["on_ground"] = r["status"] == "ground"
        if r.get("status") == "ground":
            ac.pop("altitude_ft", None)
        elif r.get("alt_ft") is not None and not r.get("stale"):
            ac["altitude_ft"] = r["alt_ft"]
        if r.get("lat") is not None and not r.get("stale"):
            ac["lat"], ac["lon"], ac["pos_ts"], ac["pos_src"] = r["lat"], r["lon"], seen, "adsb"
            ac.pop("position_label", None)
        if r.get("type") and not ac.get("aircraft_type"):
            ac["aircraft_type"] = r["type"]

    @staticmethod
    def _ring(ac: dict, now: datetime) -> dict:
        """pos_unc_m: how far from its drawn position the aircraft may be, growing with the time since the evidence for it."""
        if ac.get("lat") is not None and ac.get("pos_ts") and ac.get("pos_src") != "adsb":
            ac["pos_unc_m"] = round(
                acft.uncertainty_m(
                    ac.get("state_projected") or ac.get("state") or ac.get("phase"),
                    (now - _parse(ac["pos_ts"])).total_seconds(),
                )
            )
        return ac

    def snapshot(self) -> dict:
        with self.lock:
            now = self.clock()
            _, covered = self.roster(now)
            return {
                "version": self.version,
                "now": now.isoformat(timespec="seconds"),
                "baseline": covered,
                "replay": self.replay() if self.replay else None,
                "airport": {
                    **self.airport,
                    "icao": self.ap.cfg["icao"],
                    "lat": self.ap.lat,
                    "lon": self.ap.lon,
                    "runway": self.ap.runway_line(),
                    "runway_ids": self.ap.ids,
                    "frequency": self.cfg["radio"]["frequency_mhz"],
                    "circuits": {rid: self.ap.circuit(rid) for rid in self.ap.ids},
                    "points": list(POINTS.values()),
                },
                "aircraft": [self._ring(a, now) for a in self._view(now)],
                "feed": list(self.feed),
                "traffic": self.traffic(now),
                "api_calls_today": usage_today(),
            }
