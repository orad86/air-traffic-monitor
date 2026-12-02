"""What the analysis model is told: the answer schema (strict JSON), the system prompt (airport knowledge and the
rules for splitting a clip and deciding each aircraft's state) and the per-clip context built from the tracker state.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

from . import aircraft as acft
from . import hebrew_numbers, phonetic, schema, transponder, waypoints
from .airport import load_points
from .view import age_s, parse_time, rank

POINTS = load_points()
RECENT_OPS = 5  # airport operations notes shown in AIRPORT STATE
RECENT_PER_AIRCRAFT = 3  # last messages and last states shown per active aircraft


def _nullable(json_type, enum=None):
    field = {"type": [json_type, "null"]}
    if enum:
        field["enum"] = enum + [None]
    return field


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
        "AIRPORT KNOWLEDGE (AIP Herzlia, Oct 2025): elevation 121 ft; runway 10/28 (903 m); "
        "the circuit is NORTH of the runway at 800 ft: left-hand for runway 10, "
        "right-hand for runway 28. Herzlia CTR is GND-2000 ft. Entry/exit reporting points (Hebrew / English = code): "
        + pts
        + ". Coastal legs are flown at 800/1200/1600 ft. "
        "Bazra (בצרה) is the entry/exit point of the Herzliya CTR and is used constantly: 'at/over Bazra', "
        "'inbound from Bazra' (מבצרה), 'outbound to Bazra'; an ATC call containing 'בצהריים' (at noon) is probably "
        "בצרה mis-heard. Departures north of Shfayim and to Ganei Am / Ben Gurion need real-time controller approval "
        "('Pluto West' coordination); with no contact before Shfayim the pilot holds. Traffic joining from Bazra at "
        "2000 ft may be told to descend to 1500 ft by the Beit Berl line. Common phrases: טראפיק = traffic call, "
        "מגדל = tower, מסלול = runway, הקפה = circuit, רוח = wind, ריתוק/המתנה = hold, נחיתה = landing, "
        "המראה = takeoff, מונית/הסעה = taxi.\n"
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
"Charlie Whiskey Kilo" = CWK), but D (Delta) and B (Bravo, helicopters) are common too, and A, O, \
H occur less often. They are often shortened to the LAST TWO letters ("Whiskey Kilo" = CWK): \
match short forms against ACTIVE AIRCRAFT.
- A call that BEGINS with a callsign can be the tower calling that aircraft or a pilot announcing itself. A call that \
ENDS with a callsign is mostly a pilot answering/reading back the tower.
- Wind given by the tower almost always comes with a takeoff or landing clearance (and usually the runway).
- The runways are 10 and 28, spoken "1-0"/"אחד אפס" and "2-8"/"שתיים שמונה". Numbers right after runway/מסלול are the \
runway, never wind or altitude. Wind sounds like "280 at 10" / "רוח 270 עשר".
- Circuit vocabulary: in the circuit "עם הרוח" ("with the wind") means DOWNWIND, not the weather wind; \
also בסיס = base, פיינל = final. "מספר אחד / number one" (or just "1") from the tower sequences the aircraft as number \
one in the circuit; the pilot reads it back with the short callsign ("1 SN" = number one, Sierra November).
- Hebrew radio words: קיבלתי = roger (received), חיובי/שלילי = affirm/negative, המתן = standby, תיקון = correction, \
"שומעים?" / "קריא חמש" = radio check / readability. Numbers are spoken digit by digit; \
thousands as a unit ("אלף מאתיים" = 1200 ft). "לחץ" + four digits ("שתיים תשע שמונה שמונה") is the pressure setting \
(29.88 inHg): put it in qnh as heard.
- Standard altitudes: 800, 1200, 1600 and 2000 (שמונה מאות, אלף מאתיים, אלף שש מאות, אלפיים) are the normal CVFR \
altitudes in feet. When one of them is said it is an altitude (altitude_ft), never wind, QNH, heading or runway.
- One recording often holds several calls in a row from different speakers (pilot call, tower reply, pilot readback); \
describe the most informative one and mention the others in summary_en.
- ACTIVE AIRCRAFT lists the aircraft known to be around: those whose Mode S transponder was seen (entries with \
"transponder_s_ago", plus "status"/"altitude_ft"/"trend" while that sighting is recent) and those heard on the radio. \
The transponder is measured, not guessed: never contradict a recent status or altitude (a transponder at 900 ft is not \
taxiing; ~800 ft level fits the circuit, climbing from low altitude a departure, \
descending an approach). Mode S gives NO position: place the aircraft from the words. The transponder is only SAMPLED \
(a few seconds a minute), so an aircraft can talk before it is seen: \
when the words clearly spell three letters (e.g. "Delta Alpha Victor" = DAV), \
use exactly those letters even if no listed aircraft has them, and never replace a clearly spelled callsign by a \
different listed one. Only a garbled or partial callsign (a wrong first letter, \
two letters) is matched to the listed aircraft it is close to.
- "RULE HINTS" in the input are computed by simple rules from the transcript and may be wrong; \
use them with the context.

You receive ONE recording (the NEW CLIP) as numbered PIECES: what the speech model heard, in time order, \
each piece cut at a pause. A piece can hold several calls, and one call can be spread over several pieces. You also \
get the current state and the recent transmissions so you can tell who is calling and what a reply refers to.

Split the clip into TRANSMISSIONS (one burst of one speaker: a pilot call, a tower call, \
a readback) and each transmission into MESSAGES (the part that concerns specific aircraft). One tower burst often \
gives a different instruction to several aircraft ("CWC cleared to land 28, CSN number two, extend downwind"): \
make one message per aircraft's instruction. One message may name several aircraft when the instruction is for all of \
them ("CWC CSN report downwind").

Rules:
- text: copy the words VERBATIM. The "text" of all messages of all transmissions, concatenated in order, \
must contain exactly the words of all the pieces, in order: no word dropped, none added, none corrected, \
none reordered. Never fix a garbled word in text; put the correction in aircraft.callsign. Cut only between words. A \
transmission without any recognisable callsign still gets its words in a message (aircraft []).
- speaker (per transmission): "tower" for the controller/ground station, "aircraft" for a pilot, \
"unknown" if you cannot tell.
- aircraft (per message): every aircraft the message is from, to or about. role "sender" = the pilot who speaks (a \
pilot call is from its own aircraft); "addressee" = an aircraft the tower speaks to; \
"mentioned" = another aircraft that is only named (traffic information). callsign = the aircraft as 3 uppercase \
letters, the last letters of a 4X- registration (phonetic "Charlie Sierra November"/"צ'רלי סיירה נובמבר" -> "CSN"); \
if it matches an aircraft in ACTIVE AIRCRAFT (even with garbled letters, same flight, \
tower reply to its last call) use EXACTLY that aircraft's callsign; null when you cannot tell; \
never invent one. heard = the callsign words as they appear in the text, or null.
- reply_to: label of the earlier message this one answers (the [label] in RECENT TRANSMISSIONS), else null.
- intent: short English phrase (inbound, request taxi, ready for departure, cleared takeoff, report downwind, \
readback, landing clearance, runway vacated, ...). summary_en: one English sentence.
- airport (per transmission, not per message): runway_in_use only when the tower states the runway in use or active \
runway/landing direction, or a pilot is clearly told to land/depart on it; \
wind and qnh only if stated (e.g. "280/10", "1014"); airport_ops: ramp, taxiway, holding point, vehicles, closures, \
sweeper, parachute/helicopter activity, or other airport operations mentioned. Null when not stated. Wind and QNH said \
in a transmission belong here even when a clearance carries them.
- confidence (per transmission): how sure you are of callsigns and meaning. If the words are fragmentary or do not \
make aviation sense, say so in summary_en, set confidence "low" and do not invent clearances, positions or altitudes \
that the words do not support.
- aircraft_updates: one entry for EACH aircraft that sends or receives a message in this clip (not for "mentioned" \
ones): its STATE after the clip. States: parked; taxiing; holding (at the holding point, waiting); \
lined_up (on the runway, ready); taking_off (rolling or just rotated); rollout (after touchdown, on the runway); \
climbing; level (flying level in the area); descending; inbound (towards the airport, e.g. from Bazra); \
outbound (leaving); overhead; crosswind; downwind; base; final; landing (touching down); unknown.
  Every aircraft in ACTIVE AIRCRAFT shows its current state, how long ago it was established, \
its last messages and its transponder (status airborne/ground, altitude, \
trend). Decide the new state from ALL of that, never from the words alone:
  - An aircraft changes state gradually and cannot jump. From final it goes to landing, rollout and taxiing, \
or climbing on a go-around; it does not become downwind or holding. It cannot be in the circuit seconds after takeoff, \
nor holding seconds after downwind. The longer ago its last state, the more it may have changed; \
after a few minutes of silence anything is possible. "probably_now" says where it most likely went since (an aircraft \
on final 3 minutes ago has landed): do not re-assert the old state unless the words say so; \
when the words say nothing about where it is, keep the state with confidence "low".
  - The transponder is measured, not guessed: status ground means a ground state (parked, taxiing, holding, lined_up, \
rollout, or taking_off/landing); status airborne an airborne one. Altitude and trend tell climbing, level or descending.
  - A message says what the aircraft does or is told to do ("cleared for takeoff": it is lined_up or taking_off; \
"report downwind": it is joining the circuit). If that cannot be true for this aircraft given its state, \
the callsign was probably misheard: attribute the message to the aircraft it fits, \
or keep the current state and set confidence "low".
  - Where the aircraft IS versus where it goes or where its traffic is. "number two, \
traffic ahead of you on final" ("מספר שתיים, לפניך בפיינל"): the TRAFFIC is on final; this aircraft is behind it, \
on downwind or base, never on final. "number two behind traffic on base": \
it is on downwind. "report downwind/base/final", "join downwind", "to base 28", "descend to 1200 for base", \
"make left circuit": instructions or intentions, the aircraft is NOT there yet (still on the leg before, climbing, \
or inbound). Only a pilot report ("downwind", "on base", "final 28") or a tower statement about the aircraft itself \
("you are on final") places it on that leg. "extend downwind": downwind. "cleared to land" / "continue approach" \
without a leg: keep its current leg, or the next one if it was told to report it.
  - confidence: "high" when the words and the transponder agree, "medium" when only the words say it, \
"low" when they conflict or it is a guess. reason: one short sentence. messages: \
the numbers (1 = the first message of the clip, counting in order over all transmissions) of the messages that are \
your evidence. callsign: exactly as in the aircraft list of those messages.
  - runway (10 or 28; the old numbers 11/29 mean 10/28), clearance (only one given or read back IN THIS CLIP: \
"cleared to land 28", "hold short", "number two", ...; never copy the clearance shown in ACTIVE AIRCRAFT), \
altitude_ft (feet; a pilot may say "one thousand"), position_point (the reporting point code the aircraft is at, \
over, abeam or reports), distance_nm, circuit_side, origin, destination, aircraft_type, position_note: \
only what the messages say about THIS aircraft; null otherwise.
Answer only with the JSON object."""
)


def label(runway: str) -> str:
    """Short id of a message in the prompt: 094451 for a clip, 094451.1.2 for message 2 of transmission 1."""
    clip, _, rest = runway.partition(".")
    return clip[-7:-1] + (f".{rest}" if rest else "")


def state_view(plane: dict, now: datetime, aircraft: dict[str, dict], feed) -> dict:
    """What the model needs to decide an aircraft's next state: its current state and how old it is,
    the last transitions and what was said to or by it recently."""
    if not plane.get("state"):
        return {}
    callsign = plane["callsign"]
    recent = [f for f in feed if any(a.get("callsign") == callsign for a in f.get("aircraft") or [])][
        -RECENT_PER_AIRCRAFT:
    ]
    age = age_s(plane["state_ts"], now)
    projected, _ = acft.project(plane["state"], age)
    view = {
        "state": plane["state"],
        "state_s_ago": int(age),
        "probably_now": projected if projected != plane["state"] else None,
        "state_confidence": plane.get("state_conf"),
        "clearance": plane.get("clearance"),
        "runway": plane.get("runway"),
        "sequence": sequence_view(plane, now, aircraft),
        "last_states": [
            f"{t['to']} ({int(age_s(t['ts'], now))} s ago)" for t in plane.get("transitions", [])[-RECENT_PER_AIRCRAFT:]
        ],
        "last_messages": [f"{f['speaker']}: {f['text'][:70]}" for f in recent],
    }
    return {k: v for k, v in view.items() if v is not None and v != []}


def sequence_view(plane: dict, now: datetime, aircraft: dict[str, dict]) -> str | None:
    """The aircraft's place in the landing sequence for the prompt ("number 2 behind CWC"), None when it has none."""
    if not plane.get("seq"):
        return None
    lead = aircraft.get(plane.get("follows") or "")
    if lead is None:
        return f"number {plane['seq']}"
    if rank(lead, now) is not None:
        return f"number {plane['seq']} behind {lead['callsign']}"
    return f"number {max(1, plane['seq'] - 1)} ({lead['callsign']}, which was ahead, has landed)"


def active_entry(record: dict, now: datetime, aircraft: dict[str, dict], feed) -> dict:
    """One roster aircraft for the prompt: transponder facts, plus its state and what was said on the radio if it
    was heard."""
    plane = aircraft.get(record["callsign"]) or {}
    entry = {
        "callsign": record["callsign"],
        "type": record.get("type"),
        "status": record.get("status"),
        "altitude_ft": record.get("alt_ft"),
        "trend": record.get("trend"),
        "transponder_s_ago": record["age_s"],
    }
    if plane.get("last_seen"):
        entry |= {
            "radio_seen_s_ago": int(age_s(plane["last_seen"], now)),
            "phase": plane.get("phase"),
            "zone": plane.get("zone"),
            "point": plane.get("point"),
            "runway": plane.get("runway"),
            "from": plane.get("origin"),
            "to": plane.get("destination"),
            "last_intent": plane.get("intent"),
        }
        entry |= state_view(plane, now, aircraft, feed)
    return {k: v for k, v in entry.items() if v is not None and v != [] and v != {}}


def build_context(
    row: dict,
    pieces: list[dict],
    *,
    aircraft: dict[str, dict],
    feed,
    airport: dict,
    roster: list[dict],
    covered: bool,
    known: dict[str, int],
    traffic: list[dict],
    cfg: dict,
) -> str:
    """The user message for one clip: airport state, the aircraft around (transponder roster + heard on the radio, each
    with its state), the recent transmissions, the new clip's pieces and the rule-based hints. `traffic` is used only
    when the roster is empty (the roster entries already carry the transponder facts)."""
    now = parse_time(row["ts_utc"])
    picture_cfg = cfg["picture"]
    horizon = now - timedelta(minutes=picture_cfg["active_min"])
    active = [active_entry(r, now, aircraft, feed) for r in roster]
    on_roster = {r["callsign"] for r in roster}
    for plane in aircraft.values():
        if plane["callsign"] not in on_roster and plane.get("last_seen") and parse_time(plane["last_seen"]) >= horizon:
            age = int(age_s(plane["last_seen"], now))
            active.append(
                {
                    k: v
                    for k, v in {
                        "callsign": plane["callsign"],
                        "transponder": "not seen yet" if covered else None,
                        "radio_seen_s_ago": age,
                        "phase": plane.get("phase"),
                        "zone": plane.get("zone"),
                        "point": plane.get("point"),
                        "runway": plane.get("runway"),
                        "altitude_ft": plane.get("altitude_ft"),
                        "from": plane.get("origin"),
                        "to": plane.get("destination"),
                        "type": plane.get("aircraft_type"),
                        "last_intent": plane.get("intent"),
                    }.items()
                    if v is not None
                }
                | state_view(plane, now, aircraft, feed)
            )
    airport_state = {
        k: v
        for k, v in {
            "runway_in_use": airport["runway_in_use"],
            "wind": airport["wind"],
            "qnh": airport["qnh"],
            "recent_ops": [o["text"] for o in airport["ops"][-RECENT_OPS:]],
        }.items()
        if v
    }
    recent = list(feed)[-picture_cfg["recent_tx"] :]
    lines, prev = [], None
    for entry in recent:
        at = parse_time(entry["ts_utc"])
        gap = f"+{int((at - prev).total_seconds())}s" if prev else ""
        prev = at
        names = "/".join(a["callsign"] for a in entry.get("aircraft") or [] if a.get("callsign")) or entry.get(
            "callsign"
        )
        who = entry["speaker"] + (f" {names}" if names else "")
        lines.append(f"[{label(entry['id'])}] {at.astimezone():%H:%M:%S} {gap} {who}: {entry['text']}")
    gap_new = f" ({int((now - prev).total_seconds())}s after previous)" if prev else ""
    t_new = now.astimezone()
    transponder_line = "" if roster else transponder.prompt_line(traffic)
    text = " ".join(p["text"] for p in pieces)
    hint = phonetic.hints(text, known)
    point_hints = waypoints.hints(text)
    alts = sorted(set(hebrew_numbers.altitudes(text)))
    listing = "\n".join(
        (f"[p{i}  {p['start_s']:.1f}-{p['end_s']:.1f} s] " if "start_s" in p else f"[p{i}] ") + p["text"]
        for i, p in enumerate(pieces, 1)
    )
    return (
        f"AIRPORT STATE: {json.dumps(airport_state, ensure_ascii=False)}\n"
        f"ACTIVE AIRCRAFT: {json.dumps(active, ensure_ascii=False)}\n"
        + (transponder_line + "\n" if transponder_line else "")
        + "RECENT TRANSMISSIONS (oldest first):\n"
        + ("\n".join(lines) or "(none)")
        + f"\n\nNEW CLIP [{label(row['id'])}] {t_new:%H:%M:%S}{gap_new}; PIECES in time order:\n{listing}"
        + (f"\nRULE HINTS (callsign candidates): {hint}" if hint else "")
        + (f"\nRULE HINTS (reporting points mentioned): {point_hints}" if point_hints else "")
        + (f"\nRULE HINTS (standard altitudes mentioned, in feet): {', '.join(map(str, alts))}" if alts else "")
    )
