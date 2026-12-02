"""What the analysis model is told: the answer schema (strict JSON), the system prompt (`system`: airport facts from
config.toml, radio conventions, the rules for splitting a clip and deciding each aircraft's state) and the per-clip
context built from the tracker state (`build_context`).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from . import aircraft as acft
from . import hebrew_numbers, phonetic, schema, transponder, waypoints
from .airport import load_points
from .view import age_s, parse_time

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


def _airport(cfg: dict) -> str:
    """The AIRPORT section, from [airport] in config.toml and the reporting points file."""
    ap = cfg["airport"]
    low, high = ap["runway_ids"]
    sides = ap["circuit_sides"]
    points = "; ".join(f"{p['he']} / {p['en']} = {p['id']}" for p in POINTS.values())
    old = ", ".join(f"{k} = {v}" for k, v in ap["runway_aliases"].items())
    return f"""AIRPORT ({ap["name"]}, {ap["icao"]}; AIP charts, Oct 2025)
- Elevation {ap["elevation_ft"]} ft. Runway {low}/{high} ({ap["runway_length_m"]} m); old runway numbers: {old}.
- The circuit is NORTH of the runway at {ap["circuit_alt_ft"]} ft: {sides[low]}-hand for runway {low}, \
{sides[high]}-hand for runway {high}.
- {ap["name"]} CTR: ground to {ap["ctr_top_ft"]} ft.
- Reporting points (Hebrew / English = code): {points}. Coastal legs are flown at 800, 1200 or 1600 ft.
- Bazra (בצרה) is the main entry/exit point: "at/over Bazra", "inbound from Bazra" (מבצרה), "outbound to Bazra". \
"בצהריים" (at noon) in a call is probably בצרה misheard.
- Departures to Shfayim and north, and to Ganei Am or Ben Gurion, need real-time approval of the "Pluto West" \
controller; with no contact before Shfayim the pilot holds. Traffic joining from Bazra at 2000 ft may be told to \
descend to 1500 ft by the Beit Berl line.
"""


def system(cfg: dict) -> str:
    """The system prompt of the analysis model: what it is, the airport, the radio conventions, the input, and the rules
    for transmissions, messages and aircraft states. Airport facts come from config.toml."""
    alt = cfg["airport"]["circuit_alt_ft"]
    return (
        f"""ROLE
You keep the live air picture of {cfg["airport"]["name"]} airport from machine transcripts of its tower frequency: \
noisy Hebrew speech with English terms, between the tower and VFR pilots (departures, arrivals, taxiing, circuits). \
Expect transcription errors and fragments; repair them from the context.

"""
        + _airport(cfg)
        + f"""
RADIO CONVENTIONS
- Callsigns are three phonetic letters, the last letters of the 4X- registration. Most start with C (Charlie: \
"Charlie Whiskey Kilo" = CWK); D (Delta) and B (Bravo, helicopters) are common; A, O and H are rarer. They are often \
shortened to the last two letters ("Whiskey Kilo" = CWK).
- A call that begins with a callsign is the tower calling that aircraft or a pilot announcing itself. A call that ends \
with a callsign is mostly a pilot reading back.
- Runways are spoken "1-0" / "אחד אפס" and "2-8" / "שתיים שמונה". Numbers right after runway / מסלול are the runway, \
never wind or altitude.
- Wind from the tower ("280 at 10", "רוח 270 עשר") almost always comes with a takeoff or landing clearance.
- 800, 1200, 1600 and 2000 ft (שמונה מאות, אלף מאתיים, אלף שש מאות, אלפיים) are the standard VFR altitudes: when \
said they are an altitude, never wind, QNH, heading or runway. Digits are spoken one by one, thousands as a unit \
("אלף מאתיים" = 1200).
- "לחץ" + four digits is the pressure setting (QNH).
- In the circuit "עם הרוח" ("with the wind") means DOWNWIND, not the weather; בסיס = base, פיינל = final. \
"מספר אחד" / "number one" (or just "1") from the tower puts the aircraft first in the landing sequence; the pilot \
reads it back with the short callsign ("1 SN").
- קיבלתי = roger, חיובי / שלילי = affirm / negative, המתן = standby, תיקון = correction, "שומעים?" / "קריא חמש" = \
radio check, טראפיק = traffic, מגדל = tower, מסלול = runway, הקפה = circuit, ריתוק / המתנה = hold, נחיתה = landing, \
המראה = takeoff, מונית / הסעה = taxi.

INPUT
- AIRPORT STATE: runway in use, wind, QNH, recent airport operations.
- ACTIVE AIRCRAFT: the aircraft around. Seen by its Mode S transponder: "transponder_s_ago", and while that sighting \
is recent "status" (airborne / ground), "altitude_ft" and "trend". Mode S gives NO position. The transponder is only \
sampled (a few seconds a minute), so an aircraft can talk before it is seen ("transponder": "not seen yet"). Heard on \
the radio: its "state", how long ago it was set ("state_s_ago"), "probably_now" (where it most likely went since), \
its last states and last messages.
- RECENT TRANSMISSIONS: the last messages, oldest first, each with its [label].
- NEW CLIP: the recording to analyse, as numbered PIECES in time order: what the speech model heard, cut at pauses. \
A piece can hold several calls, and one call can be spread over several pieces.
- RULE HINTS: computed from the words by simple rules; they may be wrong.

TRANSMISSIONS AND MESSAGES
Split the clip into TRANSMISSIONS (one burst of one speaker: a pilot call, a tower call, a readback) and each \
transmission into MESSAGES (the part that concerns specific aircraft). One tower burst often instructs several \
aircraft ("CWC cleared to land 28, CSN number two, extend downwind"): one message per aircraft's instruction. A \
message names several aircraft only when the instruction is for all of them ("CWC CSN report downwind").
- text: the words VERBATIM. The texts of all messages, in order, must hold exactly the words of all the pieces: none \
dropped, added, corrected or reordered. Cut only between words. Words without a recognisable callsign still go into a \
message (aircraft []).
- speaker: "tower" (the controller), "aircraft" (a pilot) or "unknown".
- confidence: how sure you are of the callsigns and the meaning. When the words are fragmentary or make no aviation \
sense: "low", say so in summary_en, and invent no clearance, position or altitude.
- airport (per transmission): runway_in_use only when the tower states it or clears an aircraft to land or depart on \
it; wind and qnh as said (e.g. "280/10", "1014", "2988"), also when a clearance carries them; airport_ops: ramp, \
taxiway, holding point, vehicles, closures, parachute or helicopter activity. Null when not said.
- aircraft (per message): every aircraft the message is from, to or about. role "sender" = the pilot who speaks; \
"addressee" = an aircraft the tower speaks to; "mentioned" = only named (traffic information). heard = the callsign \
words as they appear in the text, or null.
- callsign: 3 uppercase letters ("צ'רלי סיירה נובמבר" / "Charlie Sierra November" = "CSN"); null when you cannot \
tell; never invent one. When the words clearly spell three letters, use exactly those, even when no listed aircraft \
has them: never replace a clearly spelled callsign with a different listed one. Only a garbled or partial callsign (a \
wrong first letter, two letters) is matched to the listed aircraft it is close to, from who was talking and what a \
reply answers.
- reply_to: the [label] of the earlier message this one answers, else null.
- intent: a short English phrase (inbound, request taxi, ready for departure, cleared takeoff, report downwind, \
readback, landing clearance, runway vacated, ...). summary_en: one English sentence.

AIRCRAFT STATES
aircraft_updates: one entry for EACH aircraft that sends or receives a message in this clip (not the "mentioned" \
ones), with its STATE after the clip: parked; taxiing; holding (at the holding point); lined_up (on the runway, \
ready); taking_off (rolling or just airborne); rollout (after touchdown, on the runway); climbing; level (level in the \
area); descending; inbound (towards the airport, e.g. from Bazra); outbound (leaving); overhead; crosswind; downwind; \
base; final; landing (touching down); unknown.
Decide from the words AND the aircraft's current state, its age and its transponder, never from the words alone:
- An aircraft changes state gradually and cannot jump. From final it goes to landing, rollout and taxiing, or \
climbing on a go-around; it never becomes downwind or holding. It cannot be in the circuit seconds after takeoff, nor \
holding seconds after downwind. The older its state, the more may have changed; after a few minutes of silence \
anything is possible. Do not re-assert an old state the words do not repeat ("probably_now"); when the words do not \
say where it is, keep its state with confidence "low".
- The transponder is measured, not guessed. Status ground means a ground state (parked, taxiing, holding, lined_up, \
taking_off, rollout, landing); airborne an airborne one. Altitude and trend tell climbing, level or descending; about \
{alt} ft and level fits the circuit.
- A message says what the aircraft does or is told to do ("cleared for takeoff": lined_up or taking_off). If that \
cannot be true for this aircraft, the callsign was probably misheard: give the message to the aircraft it fits, or \
keep the state with confidence "low".
- Where the aircraft IS, not where it goes or where its traffic is. "number two, traffic ahead of you on final" \
("מספר שתיים, לפניך בפיינל"): the TRAFFIC is on final; this aircraft is behind it, on downwind or base, never on \
final. "number two behind traffic on base": downwind. "report downwind / base / final", "join downwind", "to base \
28", "descend to 1200 for base", "make left circuit" are instructions: the aircraft is not there yet. Only a pilot \
report ("downwind", "on base", "final 28") or the tower saying where the aircraft is ("you are on final") places it on \
a leg; "extend downwind" means downwind. "cleared to land" / "continue approach" without a leg: keep its leg, or the \
next one if it was told to report it.
- A descent or level-off in the circuit ("descend to 600", "continue approach") changes the height, not the leg: the \
aircraft stays on downwind, base or final; it does not become descending or level.
- confidence: "high" when the words and the transponder agree, "medium" when only the words say it, "low" when they \
conflict or you guess. reason: one short sentence. messages: the numbers of the messages that are your evidence (1 = \
the first message of the clip, counting over all transmissions). callsign: exactly as in those messages' aircraft.
- Fields, only what the messages say about THIS aircraft, else null: runway; clearance (given or read back IN THIS \
CLIP: "cleared to land 28", "hold short", "number two"; never copy the clearance shown in ACTIVE AIRCRAFT); \
altitude_ft (feet); position_point (the code of the reporting point it is at, over, abeam or reports); distance_nm; \
circuit_side (only when "left" / "right" (שמאל / ימין) is said; otherwise null: the circuit is north of the runway); \
origin; destination; aircraft_type; position_note.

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
    lead_now = acft.project(lead["state"], age_s(lead["state_ts"], now))[0] if lead.get("state_ts") else None
    if not acft.landed(lead_now):
        return f"number {plane['seq']} behind {lead['callsign']}"
    return f"number {max(1, plane['seq'] - 1)} ({lead['callsign']}, which was ahead, has landed)"


def aircraft_entry(
    callsign: str, sighting: dict | None, covered: bool, now: datetime, aircraft: dict[str, dict], feed
) -> dict:
    """One ACTIVE AIRCRAFT entry: the transponder facts when it was seen (else "not seen yet" while bursts run), and
    what the radio says (its state, point, route, last messages) when it was heard."""
    plane = aircraft.get(callsign) or {}
    entry: dict = {"callsign": callsign}
    if sighting:
        entry |= {
            "type": sighting.get("type"),
            "status": sighting.get("status"),
            "altitude_ft": sighting.get("alt_ft"),
            "trend": sighting.get("trend"),
            "transponder_s_ago": sighting["age_s"],
        }
    elif covered:
        entry["transponder"] = "not seen yet"
    if plane.get("last_seen"):
        entry |= {"radio_seen_s_ago": int(age_s(plane["last_seen"], now))}
        if not sighting:
            entry |= {"altitude_ft": plane.get("altitude_ft"), "type": plane.get("aircraft_type")}
        entry |= {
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
    zone = ZoneInfo(cfg["airport"]["timezone"])  # clock times as the controllers say them
    picture_cfg = cfg["picture"]
    horizon = now - timedelta(minutes=picture_cfg["active_min"])
    active = [aircraft_entry(r["callsign"], r, covered, now, aircraft, feed) for r in roster]
    on_roster = {r["callsign"] for r in roster}
    for plane in aircraft.values():
        if plane["callsign"] not in on_roster and plane.get("last_seen") and parse_time(plane["last_seen"]) >= horizon:
            active.append(aircraft_entry(plane["callsign"], None, covered, now, aircraft, feed))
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
        lines.append(f"[{label(entry['id'])}] {at.astimezone(zone):%H:%M:%S} {gap} {who}: {entry['text']}")
    gap_new = f" ({int((now - prev).total_seconds())}s after previous)" if prev else ""
    t_new = now.astimezone(zone)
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
