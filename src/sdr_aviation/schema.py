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
                                      "text": "...", "intent": ..., "phase": ..., ...}]}]}

Besides the transcript, a document carries `aircraft_updates`: one state proposal per aircraft the clip concerns
(see aircraft.py), each naming the messages that are its evidence:

     "aircraft_updates": [{"callsign": "CWC", "state": "final", "messages": [1], "confidence": "high", "reason": "...",
                           "runway": "28", "clearance": "cleared to land", "altitude_ft": 600, "position_point": null, ...}]

Invariant (`partition_ok`): the message texts, in order, contain exactly the words of the pieces: nothing is dropped
between aircraft and nothing is invented. Everything the tracker and the dashboard need is derived from this with
`flat_records`: one record per message, the shape the tracker applies and the feed shows.
"""

from __future__ import annotations

import bisect
import re
from datetime import datetime, timedelta

SCHEMA_VERSION = 1
SPEAKERS = ("tower", "aircraft", "unknown")
ROLES = ("sender", "addressee", "mentioned")
MATCHES = (
    "exact",
    "short_form",
    "snapped",
    "context",
    "none",
)  # context: the words spell no callsign, linked to a known aircraft by context
FACT_KEYS = (
    "reply_to",
    "intent",
    "summary_en",
    "phase",
    "zone",
    "position_point",
    "runway",
    "circuit_side",
    "distance_nm",
    "altitude_ft",
    "origin",
    "destination",
    "aircraft_type",
    "position_note",
)  # per message (old rows, pre aircraft states)
MESSAGE_KEYS = ("reply_to", "intent", "summary_en")  # per message now: what was said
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


def words(text: str) -> list[str]:
    """Words of a text, ignoring case, punctuation and the apostrophes of Hebrew letters (צ'רלי == צרלי)."""
    return re.findall(r"\w+", (text or "").lower().replace("'", "").replace("’", "").replace("׳", ""))


def partition_ok(piece_texts: list[str], transmissions: list[dict]) -> bool:
    """Do the message texts, in order, hold exactly the words of the pieces?"""
    said = [w for t in transmissions for m in t["messages"] for w in words(m["text"])]
    return said == [w for p in piece_texts for w in words(p)]


def locate(pieces: list[dict], transmissions: list[dict], duration_s: float) -> None:
    """Set t0_s / t1_s of every transmission (offsets in the clip) from where its words fall in the pieces, and its text.
    A transmission spans from the start of the piece holding its first word to the end of the piece holding its last."""
    starts = [p["start_s"] for p in pieces]
    ends = [p.get("end_s", starts[i + 1] if i + 1 < len(starts) else duration_s) for i, p in enumerate(pieces)]
    cum, n = [], 0
    for p in pieces:
        n += len(words(p["text"]))
        cum.append(n)
    pos = 0
    for t in transmissions:
        t["text"] = " ".join(m["text"].strip() for m in t["messages"])
        k = sum(len(words(m["text"])) for m in t["messages"])
        if not pieces or k == 0:
            t["t0_s"], t["t1_s"] = 0.0, round(duration_s, 2)
            continue
        first = min(bisect.bisect_right(cum, pos), len(pieces) - 1)
        last = min(bisect.bisect_right(cum, pos + k - 1), len(pieces) - 1)
        t["t0_s"], t["t1_s"] = round(starts[first], 2), round(ends[last], 2)
        pos += k


def pieces_of(row: dict) -> list[dict]:
    """The pieces of a transcription row: `pieces` when the speech stage kept them, else one per non-empty line of the
    text (rows from before per-call transcription). Empty pieces are skipped; end_s is filled in."""
    dur = float(row.get("duration_s") or 0)
    src = [p for p in row.get("pieces", []) if (p.get("text") or "").strip()]
    if not src:
        src = [{"start_s": None, "text": line.strip()} for line in (row.get("text") or "").split("\n") if line.strip()]
    out = []
    for i, p in enumerate(src):
        d = {"text": p["text"].strip(), "attempts": p.get("attempts", 1)}
        if p.get("start_s") is not None:
            d["start_s"] = p["start_s"]
            d["end_s"] = (
                src[i + 1]["start_s"] if i + 1 < len(src) and src[i + 1].get("start_s") is not None else round(dur, 2)
            )
        out.append(d)
    return out


def primary(aircraft: list[dict]) -> dict | None:
    """The aircraft a message is mainly about: its sender, else its first addressee (skipping unresolved ones)."""
    for role in ("sender", "addressee"):
        for a in aircraft:
            if a.get("role") == role and a.get("callsign"):
                return a
    return None


def message_id(clip: str, n: int, m: int) -> str:
    return f"{clip}.{n}.{m}"


def clip_of(rid: str) -> str:
    """The clip id of a message id (or of a clip id itself)."""
    return rid.split(".")[0]


def flat_records(doc: dict) -> list[dict]:
    """One record per message: the shape the tracker applies and the feed shows (also the shape of old picture rows).
    Airport facts go on the first message of their transmission only, so they are applied once per burst. Each aircraft
    state update rides on the record of the last message that is its evidence and concerns that aircraft (`updates`),
    so a replay applies it at the right moment and the aircraft is marked as heard."""
    t0 = datetime.fromisoformat(doc["ts_utc"])
    l0 = datetime.fromisoformat(doc["ts_local"])
    out = []
    for t in doc["transmissions"]:
        for m_i, m in enumerate(t["messages"], 1):
            pr = primary(m["aircraft"])
            rec = {
                "id": message_id(doc["clip"], t["n"], m_i),
                "clip": doc["clip"],
                "n": t["n"],
                "m": m_i,
                "ts_utc": (t0 + timedelta(seconds=t["t0_s"])).isoformat(),
                "ts_local": (l0 + timedelta(seconds=t["t0_s"])).isoformat(),
                "duration_s": round(t["t1_s"] - t["t0_s"], 2),
                "audio": doc["audio"],
                "audio_start_s": t["t0_s"],
                "audio_end_s": t["t1_s"],
                "text": m["text"],
                "speaker": t["speaker"],
                "confidence": t.get("confidence", "medium"),
                "aircraft": m["aircraft"],
                "callsign": pr["callsign"] if pr else None,
            }
            rec |= {k: m.get(k) for k in FACT_KEYS}
            rec |= {k: (t.get("airport") or {}).get(k) if m_i == 1 else None for k in AIRPORT_KEYS}
            if pr and pr.get("xpdr"):
                rec["xpdr"] = pr["xpdr"]
            out.append(rec)
    for u in doc.get("aircraft_updates") or []:
        refs = [k - 1 for k in u.get("messages") or [] if 1 <= k <= len(out)]
        mine = [
            i
            for i, r in enumerate(out)
            if any(
                a.get("callsign") == u["callsign"] and a.get("role") in ("sender", "addressee") for a in r["aircraft"]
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
            out[i].setdefault("updates", []).append(u)
    return out


def state_updates(docs: list[dict]) -> list[dict]:
    """The aircraft state updates of transcript documents as {callsign, ts (epoch s), state, status}, for aircraft.check_updates."""
    out = []
    for d in docs:
        for r in flat_records(d):
            for u in r.get("updates") or []:
                x = (
                    next(
                        (a.get("xpdr") for a in r["aircraft"] if a.get("callsign") == u["callsign"] and a.get("xpdr")),
                        None,
                    )
                    or {}
                )
                out.append(
                    {
                        "callsign": u["callsign"],
                        "ts": datetime.fromisoformat(r["ts_utc"]).timestamp(),
                        "state": u["state"],
                        "status": x.get("status"),
                    }
                )
    return out


def validate(doc: dict) -> list[str]:
    """Problems found in a transcript document (empty list = valid). Used by tests and when reading logs."""
    bad = []
    if doc.get("schema_version") != SCHEMA_VERSION:
        bad.append(f"schema_version {doc.get('schema_version')!r}")
    for k in ("clip", "ts_utc", "ts_local", "duration_s", "audio", "transmissions"):
        if k not in doc:
            bad.append(f"missing {k}")
    from . import aircraft as _aircraft

    for u in doc.get("aircraft_updates", []):
        if u.get("state") not in _aircraft.STATES:
            bad.append(f"update {u.get('callsign')}: state {u.get('state')!r}")
    for t in doc.get("transmissions", []):
        if t.get("speaker") not in SPEAKERS:
            bad.append(f"transmission {t.get('n')}: speaker {t.get('speaker')!r}")
        if not t.get("messages"):
            bad.append(f"transmission {t.get('n')}: no messages")
        for m in t.get("messages", []):
            for a in m.get("aircraft", []):
                if a.get("role") not in ROLES:
                    bad.append(f"transmission {t.get('n')}: role {a.get('role')!r}")
                if a.get("match") not in MATCHES:
                    bad.append(f"transmission {t.get('n')}: match {a.get('match')!r}")
    return bad
