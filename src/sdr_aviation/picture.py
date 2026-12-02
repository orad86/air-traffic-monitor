"""The live air picture: the Tracker holds the state (aircraft, airport, the radio log) and updates it per clip.

Every transcribed clip goes to an LLM together with the current state (the transponder roster, the aircraft heard on
the radio with their states, the airport) and the last few transmissions (prompt.py). The model splits the clip into
transmissions and each transmission into messages for the aircraft they concern (schema.py: one tower burst can
address several aircraft). Its answer is checked (resolve.py: the message texts must hold exactly the words of the
transcript; callsigns must be supported by the words), then applied message by message (`apply`): the state machine
of each aircraft (aircraft.py) decides whether a proposed state is possible. The transcript documents are appended to
data/log/YYYY-MM-DD.transcript.jsonl, so the state is rebuilt by replaying them (no LLM needed). The dashboard view
(what each aircraft probably is NOW) is computed in view.py.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from . import aircraft as acft
from . import config, prompt, resolve, schema, storage, transponder, view
from .airport import Airport, load_points
from .config import ROOT
from .phonetic import norm_callsign
from .transcribe import client, log_usage, usage_today
from .view import age_s, parse_time

POINTS = load_points()
FEED_MAX = 400  # messages kept in the radio log (memory and the dashboard)
HISTORY_MAX = 60  # message ids kept per aircraft
TRANSITIONS_MAX = 30  # state transitions kept per aircraft
OPS_MAX = 30  # airport operations notes kept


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
        self.feed: deque[dict] = deque(maxlen=FEED_MAX)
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
        memory_s = self.cfg["transponder"]["memory_s"] if memory else None
        return transponder.roster_at(ts, self.cfg, self.xpdr_root, memory_s)

    def _known(self, now: datetime) -> tuple[dict, dict, list[dict], bool]:
        """(radio, near, roster). radio: aircraft heard on the radio in the last active_min; near: callsigns the
        transponder saw in the last memory_s that were not heard on the radio. Both map callsign -> number of calls.
        roster: the transponder roster over memory_s (for matching callsigns)."""
        roster, covered = self.roster(now, memory=True)
        horizon = now - timedelta(minutes=self.cfg["picture"]["active_min"])
        radio = {
            k: len(v["history"])
            for k, v in self.aircraft.items()
            if v.get("last_seen") and parse_time(v["last_seen"]) >= horizon
        }
        return radio, {c: 0 for c in transponder.callsigns(roster) if c not in radio}, roster, covered

    def nearby_callsigns(self) -> list[str]:
        """Callsigns the transponder saw recently (memory_s): the speech-prompt hints of [transponder] stt_hints."""
        roster, _ = self.roster(self.clock(), memory=True)
        return transponder.callsigns(roster)

    # ---- persistence ----------------------------------------------------
    def _load(self) -> None:
        """Replay the transcript documents, oldest first."""
        for doc in storage.read_days(self.cfg, storage.TRANSCRIPT, self.root):
            for rec in schema.flat_records(doc):
                self.apply(rec)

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

    def apply(self, rec: dict) -> None:
        """Apply one message: airport facts, then its facts to every aircraft it is from or to, then the aircraft state
        updates it carries. `rec` is a flat record (schema.flat_records)."""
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
                note = {"ts": ts, "id": rec["id"], "text": rec["airport_ops"]}
                self.airport["ops"] = (self.airport["ops"] + [note])[-OPS_MAX:]

            targets: list[tuple[str, dict | None]] = []
            for a in rec.get("aircraft") or []:
                c = norm_callsign(a.get("callsign"))
                if c and a.get("role") in ("sender", "addressee") and c not in [t[0] for t in targets]:
                    targets.append((c, a.get("xpdr")))
            for c, x in targets:
                self._update_aircraft(c, rec, x, ts, rid)
            changes = []
            for u in rec.get("updates") or []:  # state proposals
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
            (a["xpdr"] for a in rec.get("aircraft") or [] if norm_callsign(a.get("callsign")) == cs and a.get("xpdr")),
            None,
        )
        status = transponder.sighting_status(x)
        prev, prev_ts = ac.get("state"), ac.get("state_ts")
        age = age_s(prev_ts, parse_time(ts)) if prev_ts else None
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
        )[-TRANSITIONS_MAX:]
        ac["phase"], zone = state, acft.STATE_ZONE.get(state)  # the dashboard reads phase / zone
        ac["zone"] = zone
        if zone is None:
            ac.pop("zone")
        ac["on_ground"] = acft.on_ground(state)
        # a clearance lives while it fits the state (takeoff: until airborne; landing: until rollout; "number two": until it
        # lands), a new one replaces it; the model often copies the old one from the prompt, so it is checked as well
        new_clr = u.get("clearance")
        if new_clr and acft.clearance_fits(new_clr, state):
            ac["clearance"] = new_clr
        elif not acft.clearance_fits(ac.get("clearance"), state):
            ac.pop("clearance", None)
        n = acft.sequence_number(new_clr) if new_clr and acft.clearance_fits(new_clr, state) else None
        if n:  # "number two": its place in the landing sequence and the aircraft it follows
            ahead = view.ahead(self.aircraft, cs, parse_time(ts))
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
            nm = u.get("distance_nm")
            pos = self._locate(ac, zone, nm, 0.0 if zone in acft.CIRCUIT and not nm else None)
            if pos:
                ac["lat"], ac["lon"], ac["pos_ts"] = pos[0], pos[1], ts
                ac.pop("position_label", None)
        if x:  # measured facts last: altitude, ADS-B position, air/ground
            self._apply_xpdr(ac, x, u.get("altitude_ft"), ts)

    def _locate(self, ac: dict, zone: str, nm: float | None = None, frac: float | None = None):
        """(lat, lon) of an aircraft in a zone, on its runway (else the one in use) and circuit side; see Airport.locate."""
        return self.ap.locate(zone, ac.get("runway") or self.airport["runway_in_use"], ac.get("circuit_side"), nm, frac)

    def _apply_xpdr(self, ac: dict, x: dict, said_alt, ts: str) -> None:
        """Measured transponder facts over the words: air/ground, altitude, ADS-B position."""
        ac["xpdr"] = x
        st = transponder.sighting_status(x)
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
        """An aircraft was heard (sender or addressee): its history, and the facts the words give without the model (a
        spelled reporting point, one standard altitude; see `_finish`). The state comes from `_apply_state`."""
        ac = self.aircraft.setdefault(cs, {"callsign": cs, "history": []})
        ac["last_seen"] = ts
        ac["intent"] = rec.get("intent")
        ac["history"] = (ac["history"] + [rec["id"]])[-HISTORY_MAX:]
        if rec.get("position_point"):
            ac["point"] = rec["position_point"]
        if rec.get("altitude_ft") is not None:
            ac["altitude_ft"] = rec["altitude_ft"]
        if rid:
            ac["runway"] = rid
        pt = POINTS.get(rec.get("position_point") or "")
        if pt:
            ac["lat"], ac["lon"], ac["pos_ts"] = pt["lat"], pt["lon"], ts
            ac["position_label"] = pt["en"]
        ac["on_ground"] = acft.on_ground(ac.get("state"))
        if ac["on_ground"] and rec.get("altitude_ft") is None:
            ac.pop("altitude_ft", None)  # a stale airborne altitude must not stick to a parked/taxiing aircraft
        if x:  # the transponder is the baseline: measured facts beat words, applied last
            self._apply_xpdr(ac, x, rec.get("altitude_ft"), ts)

    # ---- LLM -------------------------------------------------------------
    def _context(self, row: dict, pieces: list[dict]) -> str:
        """The user message for one clip (see prompt.build_context), from the state at the clip's time."""
        now = parse_time(row["ts_utc"])
        radio, near, roster, covered = self._known(now)
        traffic = [] if roster else self.traffic(now)
        with self.lock:
            return prompt.build_context(
                row,
                pieces,
                aircraft=self.aircraft,
                feed=list(self.feed),
                airport=self.airport,
                roster=roster,
                covered=covered,
                known=radio | near,
                traffic=traffic,
                cfg=self.cfg,
            )

    def extract(self, context: str, api=None) -> dict:
        """One LLM call: the clip analysis as a dict (strict JSON schema)."""
        api = api or client()
        model = config.model("extract")
        r = api.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": prompt.SYSTEM}, {"role": "user", "content": context}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "clip", "strict": True, "schema": prompt.SCHEMA},
            },
        )
        u = getattr(r, "usage", None)
        log_usage("picture", model, tokens=getattr(u, "total_tokens", None))
        return json.loads(r.choices[0].message.content)

    def ingest(self, row: dict, api=None) -> list[dict]:
        """Analyse one transcribed clip: split it into transmissions and messages, update the picture, log the transcript
        document. Returns the flat records that were applied (one per message)."""
        pieces = schema.pieces_of(row)
        if not pieces:
            return []
        texts = [p["text"] for p in pieces]
        ctx = self._known(parse_time(row["ts_utc"]))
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
            trs, structure = resolve.fallback_transmissions(pieces), "fallback"
        resolve.complete_transmissions(trs, pieces, row, *ctx[:3])
        updates = resolve.resolve_updates(out_updates, trs)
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
        storage.append_jsonl(storage.day_file(self.cfg, row["id"][:10], storage.TRANSCRIPT, self.root), doc)
        flat = schema.flat_records(doc)
        for rec in flat:
            self.apply(rec)
        return flat

    def aircraft_view(self, now: datetime) -> list[dict]:
        """The aircraft list as the dashboard shows it at `now` (see view.aircraft_list)."""
        roster, covered = self.roster(now)
        return view.aircraft_list(
            self.aircraft, roster, covered, now, self.cfg["transponder"]["window_s"], self._locate
        )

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
                "aircraft": [view.ring(a, now) for a in self.aircraft_view(now)],
                "feed": list(self.feed),
                "traffic": self.traffic(now),
                "api_calls_today": usage_today(),
            }
