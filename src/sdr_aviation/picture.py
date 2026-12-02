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


def _newer(sighting: dict | None, ts: str, state_ts: str | None) -> bool:
    """Was the sighting (age_s seconds before ts) taken after the evidence for the aircraft's state? Only then may it
    decide air/ground and altitude: CDK said "vacating" (rollout), and a sighting from before its landing clearance
    still said airborne 1500 ft. Compared to the second, like the stored times (the same rule as
    view.merge_transponder)."""
    if not sighting:
        return False
    if not state_ts:
        return True
    seen_at = parse_time(ts) - timedelta(seconds=sighting.get("age_s") or 0)
    return int(seen_at.timestamp()) > int(parse_time(state_ts).timestamp())


class Tracker:
    """The air picture: airport facts, the aircraft and their states, and the radio log, built from analysed clips."""

    def __init__(self, cfg: dict, root: Path = ROOT, transponder_root: Path | None = None):
        self.cfg, self.root = cfg, root
        self.transponder_root = (
            transponder_root or root
        )  # where the transponder log lives (a replay's temp root has none)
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
        return transponder.traffic_at(ts, self.cfg, self.transponder_root)

    def roster(self, ts: datetime, memory: bool = False) -> tuple[list[dict], bool]:
        """(roster, covered): the transponder roster at ts (aircraft with a callsign seen in the last window_s,
        or memory_s with memory=True), and whether a burst ran recently. The roster CONFIRMS aircraft (who, how high,
        air or ground); it is a sample, so an aircraft missing from it may still be on the frequency."""
        memory_s = self.cfg["transponder"]["memory_s"] if memory else None
        return transponder.roster_at(ts, self.cfg, self.transponder_root, memory_s)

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
            for record in schema.flat_records(doc):
                self.apply(record)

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

    def _feed_entry(self, record: dict, callsign: str | None) -> dict:
        """A line of the log: one message. `aircraft` lists who it concerns (sender/addressee) so an aircraft's thread
        holds exactly its own messages, even when one burst was addressed to several aircraft."""
        who = [
            {"callsign": norm_callsign(a["callsign"]), "role": a["role"]}
            for a in record.get("aircraft") or []
            if a.get("callsign") and a.get("role") in ("sender", "addressee")
        ]
        return {k: record.get(k) for k in self.FEED_KEYS} | {
            "callsign": callsign,
            "aircraft": who or ([{"callsign": callsign, "role": "sender"}] if callsign else []),
        }

    def apply(self, record: dict) -> None:
        """Apply one message: airport facts, then its facts to every aircraft it is from or to, then the aircraft state
        updates it carries. `record` is a flat record (schema.flat_records)."""
        with self.lock:
            ts = record["ts_utc"]
            callsign = norm_callsign(record.get("callsign"))
            if record.get("confidence") == "low":
                # Unreliable transcript: keep it in the feed but let it change nothing in the picture.
                self.feed.append(self._feed_entry(record, callsign if callsign in self.aircraft else None))
                self.version += 1
                return
            runway = self.ap.norm_runway(record.get("runway_in_use"))
            if runway:
                self.airport["runway_in_use"], self.airport["runway_ts"] = runway, ts
            for key in ("wind", "qnh"):
                if record.get(key):
                    self.airport[key] = record[key]
            if record.get("airport_ops"):
                note = {"ts": ts, "id": record["id"], "text": record["airport_ops"]}
                self.airport["ops"] = (self.airport["ops"] + [note])[-OPS_MAX:]

            targets: list[tuple[str, dict | None]] = []
            for mention in record.get("aircraft") or []:
                target = norm_callsign(mention.get("callsign"))
                if target and mention.get("role") in ("sender", "addressee") and target not in [t[0] for t in targets]:
                    targets.append((target, mention.get("xpdr")))
            for target, sighting in targets:
                self._update_aircraft(target, record, sighting, ts, runway)
            changes = []
            for update in record.get("updates") or []:  # state proposals
                if target := norm_callsign(update.get("callsign")):
                    self._apply_state(target, update, record, ts, runway)
                    plane = self.aircraft[target]
                    changes.append(
                        {
                            "callsign": target,
                            "state": plane["state"],
                            "confidence": plane["state_conf"],
                            "flag": (plane.get("flags") or [None])[0],
                        }
                    )

            entry = self._feed_entry(record, callsign)
            if changes:
                entry["states"] = changes  # the state change this message caused: shown under it in the radio log
            self.feed.append(entry)
            self.version += 1

    def _apply_state(self, callsign: str, update: dict, record: dict, ts: str, runway: str | None) -> None:
        """Apply one state proposal: check it against the aircraft's previous state and the transponder,
        accept it (with low confidence and a flag when it is impossible),
        then place the aircraft. Replaying the log gives the same result."""
        plane = self.aircraft.setdefault(callsign, {"callsign": callsign, "history": []})
        state = update["state"]
        sighting = next(
            (
                a["xpdr"]
                for a in record.get("aircraft") or []
                if norm_callsign(a.get("callsign")) == callsign and a.get("xpdr")
            ),
            None,
        )
        counts = _newer(sighting, ts, plane.get("state_ts"))
        status = transponder.sighting_status(sighting) if counts else None
        prev, prev_ts = plane.get("state"), plane.get("state_ts")
        age = age_s(prev_ts, parse_time(ts)) if prev_ts else None
        if state in ("descending", "level") and prev in acft.CIRCUIT and age is not None and age < acft.STALE_S:
            kept, _ = acft.project(prev, age)
            if kept in acft.CIRCUIT and (resolve.FIRED.update(["descent"]) or resolve.CORRECTIONS):
                # "continue approach" came back as descending, drawn 4 nm out on the extended final (CSN, 2026-12-01):
                # a descent in the circuit is a height change, the aircraft is still on its leg
                update = {
                    **update,
                    "state": kept,
                    "reason": f"{state} in the circuit: still {kept}; {update.get('reason') or ''}",
                }
                state = kept
        ok, why = acft.validate(prev, age, state, status)
        contradicted = not acft.validate(None, None, state, status)[0]  # the transponder rules this state out
        conf = update.get("confidence") or "medium"
        if not ok:
            conf = "low"  # the history or the proposal is wrong; nothing silently jumps: keep it, say so
        plane["flags"] = [why] if why else []
        if not (
            state == prev and conf == "low" and prev_ts
        ):  # a vague "still final" is no new evidence: the state keeps aging
            plane["state_ts"] = ts
        if state != prev or not plane.get("leg_ts"):
            plane["leg_ts"] = ts  # when it entered this leg: a repeat does not restart the leg
        plane["state"], plane["state_conf"], plane["state_reason"] = state, conf, update.get("reason")
        plane["transitions"] = (
            plane.get("transitions", [])
            + [
                {
                    "ts": ts,
                    "from": prev,
                    "to": state,
                    "confidence": conf,
                    "valid": ok,
                    "why": why,
                    "evidence": record["id"],
                }
            ]
        )[-TRANSITIONS_MAX:]
        plane["phase"], zone = state, acft.STATE_ZONE.get(state)  # the dashboard reads phase / zone
        plane["zone"] = zone
        if zone is None:
            plane.pop("zone")
        plane["on_ground"] = acft.on_ground(state)
        # a clearance lives while it fits the state (takeoff: until airborne; landing: until rollout; "number two":
        # until it lands), a new one replaces it; the model often copies the old one from the prompt,
        # so it is checked as well
        new_clr = update.get("clearance")
        if new_clr and acft.clearance_fits(new_clr, state):
            plane["clearance"] = new_clr
        elif not acft.clearance_fits(plane.get("clearance"), state):
            plane.pop("clearance", None)
        n = acft.sequence_number(new_clr) if new_clr and acft.clearance_fits(new_clr, state) else None
        if n:  # "number two": its place in the landing sequence and the aircraft it follows
            ahead = view.ahead(self.aircraft, callsign, parse_time(ts))
            plane["seq"], plane["seq_ts"] = n, ts
            plane["follows"] = (
                (ahead[n - 2] if len(ahead) >= n - 1 else None) if n > 1 else None
            )  # unknown aircraft ahead: no link
        elif not acft.clearance_fits("number", state):
            for key in ("seq", "seq_ts", "follows"):
                plane.pop(key, None)  # it landed or left the circuit: no longer in the sequence
        for k_src, k_dst in (
            ("origin", "origin"),
            ("destination", "destination"),
            ("aircraft_type", "aircraft_type"),
            ("position_note", "position_note"),
            ("circuit_side", "circuit_side"),
        ):
            if update.get(k_src) is not None:
                plane[k_dst] = update[k_src]
        plane["runway"] = self.ap.norm_runway(update.get("runway")) or plane.get("runway") or runway
        if update.get("altitude_ft") is not None:
            plane["altitude_ft"] = update["altitude_ft"]
        elif plane["on_ground"]:
            plane.pop("altitude_ft", None)
        point = POINTS.get(update.get("position_point") or record.get("position_point") or "")
        if contradicted:  # said holding, transponder 2400 ft: the words' position is not drawn either
            for key in ("zone", "point", "lat", "lon", "pos_ts", "position_label"):
                plane.pop(key, None)
        elif point:
            plane["lat"], plane["lon"], plane["pos_ts"], plane["position_label"] = (
                point["lat"],
                point["lon"],
                ts,
                point["en"],
            )
            plane["point"] = update.get("position_point") or record.get("position_point")
        elif zone:
            plane.pop("point", None)
            nm = update.get("distance_nm")
            pos = self._locate(plane, zone, nm, 0.0 if zone in acft.CIRCUIT and not nm else None)
            if pos:
                plane["lat"], plane["lon"], plane["pos_ts"] = pos[0], pos[1], ts
                plane.pop("position_label", None)
        if sighting:  # measured facts last: altitude, ADS-B position, air/ground
            self._apply_sighting(plane, sighting, update.get("altitude_ft"), ts, counts)

    def _locate(self, plane: dict, zone: str, nm: float | None = None, frac: float | None = None):
        """(lat, lon) of an aircraft in a zone, on its runway (else the one in use) and circuit side;
        see Airport.locate."""
        return self.ap.locate(
            zone, plane.get("runway") or self.airport["runway_in_use"], plane.get("circuit_side"), nm, frac
        )

    def _apply_sighting(self, plane: dict, sighting: dict, said_alt, ts: str, newer: bool = True) -> None:
        """Measured transponder facts over the words: air/ground, altitude, ADS-B position. Air/ground and altitude
        only from a sighting `newer` than the evidence for the aircraft's state (see _newer)."""
        plane["xpdr"] = sighting
        status = transponder.sighting_status(sighting) if newer else None
        if status:
            plane["on_ground"] = status == "ground"
        if status == "ground":
            plane.pop("altitude_ft", None)
        elif status == "airborne" and said_alt is None and sighting.get("alt_ft") is not None:
            plane["altitude_ft"] = sighting["alt_ft"]
        if sighting.get("lat") is not None:  # ADS-B aircraft: a real position
            plane["lat"], plane["lon"], plane["pos_ts"], plane["pos_src"] = sighting["lat"], sighting["lon"], ts, "adsb"
            plane.pop("position_label", None)

    def _update_aircraft(self, callsign: str, record: dict, sighting: dict | None, ts: str, runway: str | None) -> None:
        """An aircraft was heard (sender or addressee): its history, and the facts the words give without the model (a
        spelled reporting point, one standard altitude; see `_finish`). The state comes from `_apply_state`."""
        plane = self.aircraft.setdefault(callsign, {"callsign": callsign, "history": []})
        plane["last_seen"] = ts
        plane["intent"] = record.get("intent")
        plane["history"] = (plane["history"] + [record["id"]])[-HISTORY_MAX:]
        if record.get("position_point"):
            plane["point"] = record["position_point"]
        if record.get("altitude_ft") is not None:
            plane["altitude_ft"] = record["altitude_ft"]
        if runway:
            plane["runway"] = runway
        point = POINTS.get(record.get("position_point") or "")
        if point:
            plane["lat"], plane["lon"], plane["pos_ts"] = point["lat"], point["lon"], ts
            plane["position_label"] = point["en"]
        plane["on_ground"] = acft.on_ground(plane.get("state"))
        if plane["on_ground"] and record.get("altitude_ft") is None:
            plane.pop("altitude_ft", None)  # a stale airborne altitude must not stick to a parked/taxiing aircraft
        if sighting:  # the transponder is the baseline: measured facts beat words, applied last
            self._apply_sighting(
                plane, sighting, record.get("altitude_ft"), ts, _newer(sighting, ts, plane.get("state_ts"))
            )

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
        response = api.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": prompt.system(self.cfg)}, {"role": "user", "content": context}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "clip", "strict": True, "schema": prompt.SCHEMA},
            },
        )
        usage = getattr(response, "usage", None)
        log_usage("picture", model, tokens=getattr(usage, "total_tokens", None))
        return json.loads(response.choices[0].message.content)

    def ingest(self, row: dict, api=None) -> list[dict]:
        """Analyse one transcribed clip: split it into transmissions and messages, update the picture,
        log the transcript document. Returns the flat records that were applied (one per message)."""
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
        for record in flat:
            self.apply(record)
        return flat

    def aircraft_view(self, now: datetime) -> list[dict]:
        """The aircraft list as the dashboard shows it at `now` (see view.aircraft_list)."""
        roster, covered = self.roster(now)
        return view.aircraft_list(
            self.aircraft, roster, covered, now, self.cfg["transponder"]["window_s"], self._locate
        )

    def snapshot(self) -> dict:
        """Everything the dashboard shows, as of the tracker's clock: airport, aircraft list (projected to now),
        feed."""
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
