"""Session-aware aerial picture.

Every transcript goes to an LLM together with the *current state* (active aircraft, airport
status) and the last few transmissions, so it can tell which call belongs to which aircraft and
what runway/operations are in force. The LLM's structured answer is applied to the state; the
answers are also appended to data/log/YYYY-MM-DD.picture.jsonl so the state can be rebuilt by
replaying that file (no LLM needed).
"""
from __future__ import annotations

import json
import os
import re
import threading
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import hebrew_numbers, phonetic, transponder, waypoints
from .airport import GROUND_ZONES, ZONES, Airport, load_points
from .config import ROOT
from .transcribe import llm_client, log_usage

PHASES = ["parked", "taxiing", "holding", "takeoff", "departing", "circuit", "inbound",
          "landing", "airborne", "unknown"]


POINTS = load_points()


def _nullable(t, enum=None):
    d = {"type": [t, "null"]}
    if enum:
        d["enum"] = enum + [None]
    return d


SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["speaker", "callsign", "reply_to", "intent", "summary_en", "phase", "zone", "position_point", "runway",
                 "circuit_side", "distance_nm", "altitude_ft", "origin", "destination", "aircraft_type",
                 "position_note", "runway_in_use", "wind", "qnh", "airport_ops", "confidence"],
    "properties": {
        "speaker": {"type": "string", "enum": ["aircraft", "tower", "unknown"]},
        "callsign": _nullable("string"),
        "reply_to": _nullable("string"),
        "intent": {"type": "string"},
        "summary_en": {"type": "string"},
        "phase": _nullable("string", PHASES),
        "zone": _nullable("string", ZONES),
        "position_point": _nullable("string", list(POINTS)),
        "runway": _nullable("string"),
        "circuit_side": _nullable("string", ["left", "right"]),
        "distance_nm": _nullable("number"),
        "altitude_ft": _nullable("number"),
        "origin": _nullable("string"),
        "destination": _nullable("string"),
        "aircraft_type": _nullable("string"),
        "position_note": _nullable("string"),
        "runway_in_use": _nullable("string"),
        "wind": _nullable("string"),
        "qnh": _nullable("string"),
        "airport_ops": _nullable("string"),
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
}

def _knowledge() -> str:
    pts = "; ".join(f"{p['he']} / {p['en']} = {p['id']}" for p in POINTS.values())
    return (
        "AIRPORT KNOWLEDGE (AIP Herzlia, Oct 2025): elevation 121 ft; runway 10/28 (903 m); the circuit is NORTH of the "
        "runway at 800 ft: left-hand for runway 10, right-hand for runway 28. Herzlia CTR is GND-2000 ft. "
        "Entry/exit reporting points (Hebrew / English = code): " + pts + ". Coastal legs are flown at 800/1200/1600 ft. "
        "Bazra (בצרה) is the entry/exit point of the Herzliya CTR and is used constantly: 'at/over Bazra', 'inbound from Bazra' "
        "(מבצרה), 'outbound to Bazra'; an ATC call containing 'בצהריים' (at noon) is probably בצרה mis-heard. "
        "Departures north of Shfayim and to Ganei Am / Ben Gurion need real-time controller approval ('Pluto West' coordination); "
        "with no contact before Shfayim the pilot holds. Traffic joining from Bazra at 2000 ft may be told to descend to 1500 ft by "
        "the Beit Berl line. Common phrases: טראפיק = traffic call, מגדל = tower, מסלול = runway, הקפה = circuit, "
        "רוח = wind, ריתוק/המתנה = hold, נחיתה = landing, המראה = takeoff, מונית/הסעה = taxi.\n"
    )


SYSTEM = _knowledge() + """You maintain the live air picture for Herzliya airport (LLHZ, runway 10/28, Israel) from radio \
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
- When the ACTIVE AIRCRAFT entries carry "status" and "transponder_s_ago", the list is the TRANSPONDER ROSTER: the aircraft \
whose Mode S transponder was heard in the last minutes. It is the baseline of the picture and it is measured, not guessed: \
WHO is around, pressure altitude, climbing/level/descending, and status "airborne" or "ground" (GA without a squat switch \
shows the ground as a low altitude; status already accounts for that). Pick the callsign from this list: a call whose \
letters are close to a listed callsign (one letter off, or its last two letters) IS that aircraft (garbled "CWX" with CWC \
listed). Never contradict status or altitude (a transponder at 900 ft is not taxiing; ~800 ft level fits the circuit, \
climbing from low altitude a departure, descending an approach). Mode S gives NO position: place the aircraft from the \
words. Every aircraft on the frequency has a transponder, so a callsign that matches nobody on the list is a mis-hearing: \
use the closest listed callsign if one is plausible, otherwise null. Never invent an aircraft that is not on the list.
- "RULE HINTS" in the input are computed by simple rules from the transcript and may be wrong; use them with the context.

For each NEW TRANSMISSION fill the fields. You get the current state and recent transmissions so you can \
tell who is calling and what a reply refers to.

Rules:
- speaker: "tower" for the controller/ground station, "aircraft" for a pilot.
- callsign: the aircraft the transmission is from (pilot) or addressed to (tower), as 3 uppercase letters, the \
last letters of a 4X- registration (phonetic "Charlie Sierra November"/"צ'רלי סיירה נובמבר" -> "CSN"). \
If it matches an aircraft in the state (even with garbled letters, same flight, tower reply to its last call) \
use EXACTLY that aircraft's callsign. Use null when it is a general call (e.g. traffic call, broadcast) or \
you cannot tell. Never invent one.
- reply_to: id of the earlier transmission this one answers, else null.
- intent: short English phrase (inbound, request taxi, ready for departure, cleared takeoff, report downwind, \
readback, landing clearance, runway vacated, ...).
- position_point: the reporting point (code) the aircraft is at, over, abeam or reports; null if none.
- phase/zone/runway/circuit_side/distance_nm/altitude_ft/origin/destination/aircraft_type/position_note: only \
what this transmission says or clearly implies about that aircraft; null otherwise. zone is relative to \
the airport (apron, taxiway, holding_point, runway, departure, crosswind, downwind, base, final, inbound, \
outbound, overhead). altitude_ft in feet (a pilot may say altitude as "one thousand"); distance in nautical miles.
- runway: runway number mentioned for this aircraft (10 or 28; the old numbers 11/29 mean 10/28).
- runway_in_use: set only when the tower states the runway in use or active runway/landing direction, or a \
pilot is clearly told to land/depart on it; else null.
- wind, qnh: only if stated (e.g. "280/10", "1014").
- airport_ops: ramp, taxiway, holding point, vehicles, closures, sweeper, parachute/helicopter activity, \
or other airport operations mentioned; else null.
- confidence: how sure you are of callsign and meaning. If the transcript is fragmentary or does not make \
aviation sense, say so in summary_en, set confidence "low" and leave the structured fields null: do not \
invent clearances, positions or altitudes that the words do not support.
Answer only with the JSON object."""


def norm_callsign(s) -> str | None:
    if not s:
        return None
    t = re.sub(r"[^A-Z0-9]", "", str(s).upper())
    if t.startswith("4X") and len(t) > 2:
        t = t[2:]
    return t or None


def _parse(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


class Tracker:
    def __init__(self, cfg: dict, root: Path = ROOT, xpdr_root: Path | None = None):
        self.cfg, self.root = cfg, root
        self.xpdr_root = xpdr_root or root          # where the transponder log lives (a replay's temp root has none)
        self.ap = Airport(cfg["airport"])
        self.lock = threading.RLock()
        self.version = 0
        self.clock = lambda: datetime.now(timezone.utc)      # replaced by a simulated clock in replay mode
        self.replay: dict | None = None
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

    def roster(self, ts: datetime) -> tuple[list[dict], bool]:
        """(roster, gated): the transponder roster at ts (aircraft with a callsign heard in the last window_s: the
        baseline of the picture), and whether it gates the picture: roster_only and a burst ran recently. Without a
        recent burst there is no baseline to judge by and the picture is radio-only, as before."""
        roster, covered = transponder.roster_at(ts, self.cfg, self.xpdr_root)
        return roster, covered and self.cfg.get("transponder", {}).get("roster_only", True)

    def _known(self, now: datetime) -> tuple[dict, dict, list[dict], bool]:
        """(radio, near, roster, gated). radio: aircraft already linked on the radio (only those still on the roster when
        gated); near: roster callsigns not heard on the radio yet. Both map callsign -> number of calls."""
        roster, gated = self.roster(now)
        cs = transponder.callsigns(roster)
        radio = {k: len(v["history"]) for k, v in self.aircraft.items() if not gated or k in cs}
        return radio, {c: 0 for c in cs if c not in radio}, roster, gated

    def correction_context(self, minutes: int = 30) -> dict:
        """What the correction step should know: the callsigns around (the transponder roster when it is the baseline),
        transponder traffic, last few calls."""
        with self.lock:
            now = self.clock()
            active = [a for a in self.aircraft.values() if (now - _parse(a["last_seen"])).total_seconds() < minutes * 60]
            known = [a["callsign"] for a in sorted(active, key=lambda a: -len(a["history"]))][:6]
            recent = [f["text"] for f in self.feed if f.get("confidence") != "low" and f.get("text")][-4:]
        traffic = self.traffic(now)
        roster, gated = self.roster(now)
        near = transponder.callsigns(roster)
        known = near[:8] if gated else known + [c for c in near if c not in known][:6]
        return {"known": known, "recent": recent, "traffic": traffic, "traffic_callsigns": near}

    # ---- persistence ----------------------------------------------------
    def _log_dir(self) -> Path:
        return self.root / self.cfg["storage"]["log_dir"]

    def _load(self) -> None:
        for p in sorted(self._log_dir().glob("????-??-??.picture.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line:
                    self._apply(json.loads(line))

    # ---- state update (pure, no LLM) ------------------------------------
    def _apply(self, rec: dict) -> None:
        with self.lock:
            ts = rec["ts_utc"]
            cs = norm_callsign(rec.get("callsign"))
            if rec.get("confidence") == "low":
                # Unreliable transcript: keep it in the feed but let it change nothing in the picture.
                self.feed.append({k: rec.get(k) for k in (
                    "id", "ts_utc", "ts_local", "duration_s", "audio", "text", "speaker", "reply_to",
                    "intent", "summary_en", "confidence")} | {"callsign": cs if cs in self.aircraft else None})
                self.version += 1
                return
            rid = self.ap.norm_runway(rec.get("runway_in_use"))
            if rid:
                self.airport["runway_in_use"], self.airport["runway_ts"] = rid, ts
            for k in ("wind", "qnh"):
                if rec.get(k):
                    self.airport[k] = rec[k]
            if rec.get("airport_ops"):
                self.airport["ops"] = (self.airport["ops"] + [{"ts": ts, "id": rec["id"], "text": rec["airport_ops"]}])[-30:]

            if cs:
                ac = self.aircraft.setdefault(cs, {"callsign": cs, "history": []})
                ac["last_seen"] = ts
                ac["intent"] = rec.get("intent")
                ac["history"] = (ac["history"] + [rec["id"]])[-60:]
                for k_src, k_dst in (("phase", "phase"), ("zone", "zone"), ("position_point", "point"), ("altitude_ft", "altitude_ft"),
                                     ("origin", "origin"), ("destination", "destination"),
                                     ("aircraft_type", "aircraft_type"), ("position_note", "position_note"),
                                     ("circuit_side", "circuit_side")):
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
                    pos = self.ap.locate(rec["zone"], ac.get("runway") or self.airport["runway_in_use"],
                                         rec.get("circuit_side") or ac.get("circuit_side"), rec.get("distance_nm"))
                    if pos:
                        ac["lat"], ac["lon"], ac["pos_ts"] = pos[0], pos[1], ts
                ac["on_ground"] = ac.get("zone") in GROUND_ZONES if ac.get("zone") else ac.get("phase") in ("parked", "taxiing", "holding")
                if ac["on_ground"] and rec.get("altitude_ft") is None:
                    ac.pop("altitude_ft", None)   # a stale airborne altitude must not stick to a parked/taxiing aircraft
                x = rec.get("xpdr")
                if x:                             # the transponder is the baseline: measured facts beat words, applied last
                    ac["xpdr"] = x
                    st = x.get("status") or transponder.status(x)
                    if st == "airborne" and rec.get("altitude_ft") is None and x.get("alt_ft") is not None:
                        ac["altitude_ft"] = x["alt_ft"]
                    if st:
                        ac["on_ground"] = st == "ground"
                        if st == "ground":
                            ac.pop("altitude_ft", None)
                    if x.get("lat") is not None:          # ADS-B aircraft: a real position
                        ac["lat"], ac["lon"], ac["pos_ts"], ac["pos_src"] = x["lat"], x["lon"], ts, "adsb"
                        ac.pop("position_label", None)

            self.feed.append({k: rec.get(k) for k in (
                "id", "ts_utc", "ts_local", "duration_s", "audio", "text", "speaker", "callsign", "reply_to",
                "intent", "summary_en", "confidence")} | {"callsign": cs})
            self.version += 1

    # ---- LLM -------------------------------------------------------------
    def _active_entry(self, r: dict, now: datetime) -> dict:
        """One roster aircraft for the prompt: transponder facts, plus what was said on the radio if it was heard."""
        ac = self.aircraft.get(r["callsign"]) or {}
        d = {"callsign": r["callsign"], "type": r.get("type"), "status": r.get("status"), "altitude_ft": r.get("alt_ft"),
             "trend": r.get("trend"), "transponder_s_ago": r["age_s"]}
        if ac.get("last_seen"):
            d |= {"radio_seen_s_ago": int((now - _parse(ac["last_seen"])).total_seconds()), "phase": ac.get("phase"),
                  "zone": ac.get("zone"), "point": ac.get("point"), "runway": ac.get("runway"), "from": ac.get("origin"),
                  "to": ac.get("destination"), "last_intent": ac.get("intent")}
        return {k: v for k, v in d.items() if v is not None}

    def _context(self, row: dict) -> str:
        now = _parse(row["ts_utc"])
        pc = self.cfg["picture"]
        horizon = now - timedelta(minutes=pc["active_min"])
        radio, near, roster, gated = self._known(now)
        with self.lock:
            active = [self._active_entry(r, now) for r in roster] if gated else []
            for ac in ([] if gated else self.aircraft.values()):
                if _parse(ac["last_seen"]) >= horizon:
                    age = int((now - _parse(ac["last_seen"])).total_seconds())
                    active.append({k: v for k, v in {
                        "callsign": ac["callsign"], "seen_s_ago": age, "phase": ac.get("phase"),
                        "zone": ac.get("zone"), "point": ac.get("point"), "runway": ac.get("runway"), "altitude_ft": ac.get("altitude_ft"),
                        "from": ac.get("origin"), "to": ac.get("destination"), "type": ac.get("aircraft_type"),
                        "last_intent": ac.get("intent")}.items() if v is not None})
            a = self.airport
            airport = {k: v for k, v in {"runway_in_use": a["runway_in_use"], "wind": a["wind"], "qnh": a["qnh"],
                                         "recent_ops": [o["text"] for o in a["ops"][-5:]]}.items() if v}
            recent = list(self.feed)[-pc["recent_tx"]:]
        lines, prev = [], None
        for f in recent:
            t = _parse(f["ts_utc"]).astimezone()
            gap = f"+{int((_parse(f['ts_utc']) - prev).total_seconds())}s" if prev else ""
            prev = _parse(f["ts_utc"])
            who = f["speaker"] + (f" {f['callsign']}" if f.get("callsign") else "")
            lines.append(f"[{f['id'][-7:-1]}] {t:%H:%M:%S} {gap} {who}: {f['text']}")
        gap_new = f" ({int((now - prev).total_seconds())}s after previous)" if prev else ""
        t_new = now.astimezone()
        known = radio | near
        xp = "" if gated else transponder.prompt_line(self.traffic(now))     # gated: the roster IS the active-aircraft list
        hint = phonetic.hints(row["text"], known)
        wp = waypoints.hints(row["text"])
        alts = sorted(set(hebrew_numbers.altitudes(row["text"])))
        return (f"AIRPORT STATE: {json.dumps(airport, ensure_ascii=False)}\n"
                f"ACTIVE AIRCRAFT: {json.dumps(active, ensure_ascii=False)}\n"
                + (xp + "\n" if xp else "") +
                f"RECENT TRANSMISSIONS (oldest first):\n" + ("\n".join(lines) or "(none)") +
                f"\n\nNEW TRANSMISSION [{row['id'][-7:-1]}] {t_new:%H:%M:%S}{gap_new}:\n{row['text']}"
                + (f"\nRULE HINTS (callsign candidates): {hint}" if hint else "")
                + (f"\nRULE HINTS (reporting points mentioned): {wp}" if wp else "")
                + (f"\nRULE HINTS (standard altitudes mentioned, in feet): {', '.join(map(str, alts))}" if alts else ""))

    def extract(self, row: dict, api=None) -> dict:
        api = api or llm_client(self.cfg)
        model = "local" if self.cfg["picture"].get("backend") == "llama-server" else os.environ.get("EXTRACT_MODEL", "gpt-5.4-mini")
        r = api.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": self._context(row)}],
            response_format={"type": "json_schema", "json_schema": {"name": "transmission", "strict": True, "schema": SCHEMA}},
        )
        u = getattr(r, "usage", None)
        log_usage("picture", model, tokens=getattr(u, "total_tokens", None))
        return json.loads(r.choices[0].message.content)

    def ingest(self, row: dict, api=None) -> dict:
        """Analyse one transcribed transmission, update the picture, and log the analysis."""
        ex = self.extract(row, api)
        now = _parse(row["ts_utc"])
        radio, near, roster, gated = self._known(now)
        llm_cs = ex.get("callsign")
        if norm_callsign(llm_cs) in near and not phonetic.supported(norm_callsign(llm_cs), row["text"]):
            llm_cs = None          # on the roster but never heard on the radio, and the words do not support it: do not snap to it
        known = radio | near
        ex["callsign"] = phonetic.validate(llm_cs, row["text"], known) or phonetic.fallback(row["text"], known)
        if gated and ex["callsign"] and ex["callsign"] not in known:
            # Everything on the frequency transponds, so a callsign off the roster is a mis-hearing: snap to the nearest
            # roster callsign if there is a clear one, else leave the call without a callsign. Never a new aircraft.
            ex["heard_callsign"] = ex["callsign"]
            ex["callsign"] = phonetic.closest(ex["callsign"], list(known))
        if not ex.get("position_point"):
            ex["position_point"] = waypoints.fallback(row["text"])         # an unambiguous spelled point the LLM left blank
        if ex.get("altitude_ft") is None:
            alts = set(hebrew_numbers.altitudes(row["text"]))
            if len(alts) == 1:                                              # exactly one standard altitude was said
                ex["altitude_ft"] = float(alts.pop())
        rec = {k: row[k] for k in ("id", "ts_utc", "ts_local", "duration_s", "audio", "text")} | ex
        if (x := transponder.match(roster, ex["callsign"])):
            rec["xpdr"] = {k: x[k] for k in ("alt_ft", "trend", "on_ground", "status", "lat", "lon", "dist_nm", "age_s") if x.get(k) is not None}
        path = self._log_dir() / f"{row['id'][:10]}.picture.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._apply(rec)
        return rec

    # ---- view -------------------------------------------------------------
    def _roster_view(self, now: datetime, roster: list[dict]) -> list[dict]:
        """The aircraft list when the transponder is the baseline: every roster aircraft, with what was said on the radio
        merged in. Aircraft that left the roster (landed and switched off, flew away) are gone, whatever the radio said."""
        out = []
        for r in roster:
            cs = r["callsign"]
            ac = dict(self.aircraft.get(cs) or {"callsign": cs, "history": []})
            seen = (now - timedelta(seconds=r["age_s"])).isoformat(timespec="seconds")
            ac.setdefault("last_seen", seen)
            ac["heard_radio"] = bool(ac["history"])
            ac["xpdr"] = {k: r[k] for k in ("alt_ft", "trend", "on_ground", "status", "lat", "lon", "dist_nm", "age_s") if r.get(k) is not None}
            if r.get("status"):
                ac["on_ground"] = r["status"] == "ground"
            if r.get("status") == "ground":
                ac.pop("altitude_ft", None)
            elif r.get("alt_ft") is not None:
                ac["altitude_ft"] = r["alt_ft"]
            if r.get("lat") is not None:
                ac["lat"], ac["lon"], ac["pos_ts"], ac["pos_src"] = r["lat"], r["lon"], seen, "adsb"
                ac.pop("position_label", None)
            if r.get("type") and not ac.get("aircraft_type"):
                ac["aircraft_type"] = r["type"]
            out.append(ac)
        return sorted(out, key=lambda a: a["last_seen"], reverse=True)

    def snapshot(self) -> dict:
        with self.lock:
            now = self.clock()
            roster, gated = self.roster(now)
            usage = 0
            up = self._log_dir() / "usage.jsonl"
            if up.exists():
                today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                usage = sum(1 for l in up.read_text().splitlines() if f'"ts": "{today}' in l)
            return {
                "version": self.version,
                "now": now.isoformat(timespec="seconds"),
                "baseline": gated,
                "replay": self.replay() if callable(self.replay) else self.replay,
                "airport": {**self.airport, "icao": self.ap.cfg["icao"], "lat": self.ap.lat, "lon": self.ap.lon,
                            "runway": self.ap.runway_line(), "runway_ids": self.ap.ids,
                            "frequency": self.cfg["radio"]["frequency_mhz"],
                            "circuits": {rid: self.ap.circuit(rid) for rid in self.ap.ids},
                            "points": list(POINTS.values())},
                "aircraft": self._roster_view(now, roster) if gated else
                            sorted((dict(a) for a in self.aircraft.values()), key=lambda a: a["last_seen"], reverse=True),
                "feed": list(self.feed),
                "traffic": self.traffic(now),
                "api_calls_today": usage,
            }
