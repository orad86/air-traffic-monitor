"""The transcript of one audio file: transmissions, each split into messages for the aircraft they concern.

A clip can hold several transmissions (tower, pilots, readbacks), and ONE tower burst can address several aircraft
with a different instruction each. So the data is three levels, not one record per clip:

    clip -> transmissions[]  one burst of one speaker: speaker, audio range, shared airport facts (runway, wind, QNH)
              -> messages[]  the part for specific aircraft: aircraft[{callsign, role, heard, match}], text, facts

    {"schema_version": 1, "clip": "2026-12-01T094451Z", "ts_utc": ..., "ts_local": ..., "duration_s": ..., "audio": ...,
     "structure": "llm" | "fallback", "incomplete": 0,
     "pieces": [{"start_s", "end_s", "text", "attempts"}],            # what the speech model returned, per cut piece
     "transmissions": [{"n": 1, "speaker": "tower", "t0_s": 0.0, "t1_s": 9.8, "text": "...", "confidence": "high",
                        "airport": {"runway_in_use", "wind", "qnh", "airport_ops"},
                        "messages": [{"aircraft": [{"callsign": "CWC", "role": "addressee", "heard": "...",
                                                     "match": "exact", "xpdr": {...}}],
                                      "text": "...", "intent": ..., "summary_en": ..., "position_point": ...}]}]}

Besides the transcript, a document carries `aircraft_updates`: one state proposal per aircraft the clip concerns
(see aircraft.py), each naming the messages that are its evidence:

     "aircraft_updates": [{"callsign": "CWC", "state": "final", "messages": [1], "confidence": "high", "reason": "...",
                           "runway": "28", "clearance": "cleared to land", "altitude_ft": 600, "position_point": null,
                           ...}]

Invariant (`partition_ok`): the message texts, in order, contain exactly the words of the pieces: nothing is dropped
between aircraft and nothing is invented. Everything the tracker and the dashboard need is derived from this with
`flat_records`: one record per message, the shape the tracker applies and the feed shows.
"""

from __future__ import annotations

import bisect
from datetime import datetime, timedelta

from .text import words

SCHEMA_VERSION = 1
SPEAKERS = ("tower", "aircraft", "unknown")
ROLES = ("sender", "addressee", "mentioned")
# aircraft[].match (set by picture.Tracker._resolve_aircraft): exact | short_form | snapped (one letter off a known
# aircraft) | context (the words spell no callsign, linked by context) | none
MESSAGE_KEYS = ("reply_to", "intent", "summary_en")  # per message: what was said (from the model)
WORD_FACT_KEYS = ("position_point", "altitude_ft")  # per message: filled from the words by code (picture._finish)
UPDATE_KEYS = (
    "runway",
    "clearance",
    "altitude_ft",
    "position_point",
    "distance_nm",
    "circuit_side",
    "origin",
    "destination",
    "aircraft_type",
    "position_note",
)  # per aircraft state update
AIRPORT_KEYS = ("runway_in_use", "wind", "qnh", "airport_ops")  # per transmission: about the airport


def partition_ok(piece_texts: list[str], transmissions: list[dict]) -> bool:
    """Do the message texts, in order, hold exactly the words of the pieces?"""
    said = [w for t in transmissions for m in t["messages"] for w in words(m["text"])]
    return said == [w for p in piece_texts for w in words(p)]


def set_audio_ranges(pieces: list[dict], transmissions: list[dict], duration_s: float) -> None:
    """Set t0_s / t1_s of every transmission (offsets in the clip) from where its words fall in the pieces,
    and its text. A transmission spans from the start of the piece holding its first word to the end of the piece
    holding its last."""
    starts = [p["start_s"] for p in pieces]
    ends = [p.get("end_s", starts[i + 1] if i + 1 < len(starts) else duration_s) for i, p in enumerate(pieces)]
    cum, n = [], 0
    for piece in pieces:
        n += len(words(piece["text"]))
        cum.append(n)
    pos = 0
    for transmission in transmissions:
        transmission["text"] = " ".join(m["text"].strip() for m in transmission["messages"])
        count = sum(len(words(m["text"])) for m in transmission["messages"])
        if not pieces or count == 0:
            transmission["t0_s"], transmission["t1_s"] = 0.0, round(duration_s, 2)
            continue
        first = min(bisect.bisect_right(cum, pos), len(pieces) - 1)
        last = min(bisect.bisect_right(cum, pos + count - 1), len(pieces) - 1)
        transmission["t0_s"], transmission["t1_s"] = round(starts[first], 2), round(ends[last], 2)
        pos += count


def pieces_of(row: dict) -> list[dict]:
    """The pieces of a transcription row: `pieces` when the speech stage kept them, else one per non-empty line of the
    text (rows from before per-call transcription). Empty pieces are skipped; end_s is filled in."""
    dur = float(row.get("duration_s") or 0)
    src = [p for p in row.get("pieces", []) if (p.get("text") or "").strip()]
    if not src:
        src = [{"start_s": None, "text": line.strip()} for line in (row.get("text") or "").split("\n") if line.strip()]
    out = []
    for i, piece in enumerate(src):
        kept = {"text": piece["text"].strip(), "attempts": piece.get("attempts", 1)}
        if piece.get("start_s") is not None:
            kept["start_s"] = piece["start_s"]
            kept["end_s"] = (
                src[i + 1]["start_s"] if i + 1 < len(src) and src[i + 1].get("start_s") is not None else round(dur, 2)
            )
        out.append(kept)
    return out


def primary(aircraft: list[dict]) -> dict | None:
    """The aircraft a message is mainly about: its sender, else its first addressee (skipping unresolved ones)."""
    for role in ("sender", "addressee"):
        for mention in aircraft:
            if mention.get("role") == role and mention.get("callsign"):
                return mention
    return None


def message_id(clip: str, n: int, m: int) -> str:
    """The id of message m of transmission n in a clip: <clip>.<n>.<m>."""
    return f"{clip}.{n}.{m}"


def flat_records(doc: dict) -> list[dict]:
    """One record per message: the shape the tracker applies and the feed shows.
    Airport facts go on the first message of their transmission only, so they are applied once per burst. Each aircraft
    state update rides on the record of the last message that is its evidence and concerns that aircraft (`updates`),
    so a replay applies it at the right moment and the aircraft is marked as heard."""
    t0 = datetime.fromisoformat(doc["ts_utc"])
    l0 = datetime.fromisoformat(doc["ts_local"])
    out = []
    for transmission in doc["transmissions"]:
        for m_i, message in enumerate(transmission["messages"], 1):
            main = primary(message["aircraft"])
            record = {
                "id": message_id(doc["clip"], transmission["n"], m_i),
                "clip": doc["clip"],
                "n": transmission["n"],
                "m": m_i,
                "ts_utc": (t0 + timedelta(seconds=transmission["t0_s"])).isoformat(),
                "ts_local": (l0 + timedelta(seconds=transmission["t0_s"])).isoformat(),
                "duration_s": round(transmission["t1_s"] - transmission["t0_s"], 2),
                "audio": doc["audio"],
                "audio_start_s": transmission["t0_s"],
                "audio_end_s": transmission["t1_s"],
                "text": message["text"],
                "speaker": transmission["speaker"],
                "confidence": transmission.get("confidence", "medium"),
                "aircraft": message["aircraft"],
                "callsign": main["callsign"] if main else None,
            }
            record |= {k: message.get(k) for k in (*MESSAGE_KEYS, *WORD_FACT_KEYS)}
            record |= {k: (transmission.get("airport") or {}).get(k) if m_i == 1 else None for k in AIRPORT_KEYS}
            if main and main.get("xpdr"):
                record["xpdr"] = main["xpdr"]
            out.append(record)
    for update in doc.get("aircraft_updates") or []:
        refs = [k - 1 for k in update.get("messages") or [] if 1 <= k <= len(out)]
        mine = [
            i
            for i, r in enumerate(out)
            if any(
                a.get("callsign") == update["callsign"] and a.get("role") in ("sender", "addressee")
                for a in r["aircraft"]
            )
        ]
        own_refs = [i for i in refs if i in mine]  # evidence that is really about this aircraft
        if own_refs:
            i = max(own_refs)
        elif mine:
            i = mine[-1]
        else:
            i = max(refs) if refs else len(out) - 1
        if out:
            out[i].setdefault("updates", []).append(update)
    return out


def state_updates(docs: list[dict]) -> list[dict]:
    """The aircraft state updates of transcript documents as {callsign, ts (epoch s), state, status},
    for aircraft.check_updates."""
    out = []
    for doc in docs:
        for record in flat_records(doc):
            for update in record.get("updates") or []:
                sighting = (
                    next(
                        (
                            a.get("xpdr")
                            for a in record["aircraft"]
                            if a.get("callsign") == update["callsign"] and a.get("xpdr")
                        ),
                        None,
                    )
                    or {}
                )
                out.append(
                    {
                        "callsign": update["callsign"],
                        "ts": datetime.fromisoformat(record["ts_utc"]).timestamp(),
                        "state": update["state"],
                        "status": sighting.get("status"),
                    }
                )
    return out
