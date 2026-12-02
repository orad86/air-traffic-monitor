"""Checks on the model's answer for one clip, before anything is applied (pure functions, no state).

- resolve_aircraft: is each callsign the model named supported by the words? A clean spelled callsign is kept even
  if nobody knows it yet; a garbled one is snapped to the one known aircraft it is close to, or dropped.
- complete_transmissions: numbering, resolved aircraft, the position/altitude the words give, audio ranges.
- resolve_updates: keep only state proposals for aircraft the clip really concerns.
- fallback_transmissions: the answer did not reproduce the words: keep every piece as a raw, low-confidence message.
"""

from __future__ import annotations

from collections import Counter

from . import aircraft as acft
from . import hebrew_numbers, phonetic, schema, transponder, waypoints
from .phonetic import norm_callsign
from .text import hamming

CORRECTIONS = True  # TEMPORARY (issue #56): the model corrections, switched off for the measurement
FIRED: Counter = Counter()  # TEMPORARY (issue #56): how often each correction would apply


def resolve_aircraft(mention: dict, text: str, radio: dict, near: dict, roster: list[dict]) -> dict:
    """One aircraft of a message, checked against what is known (heard on the radio, or seen by the transponder):
    - the callsign must be supported by the words (the model must not guess from context);
    - a CLEAN callsign (3 letters spelled in the words, starting with a local first letter) is kept as it is, even when
      nobody knows it yet: the transponder bursts only sample the traffic, so it is a new aircraft, not a mis-hearing,
      and it is never re-assigned to a different known aircraft one letter away;
    - a weak one (garbled first letter, a short form) is snapped to the one known callsign it is close to, else dropped.
    `confirmed` says whether the transponder has seen the aircraft."""
    role = mention.get("role") if mention.get("role") in schema.ROLES else "mentioned"
    raw = norm_callsign(mention.get("callsign"))
    known = radio | near
    callsign = raw
    spelled = phonetic.spelled(text)
    if callsign and spelled and not phonetic.supported(callsign, text):
        callsign = (
            None  # the words spell a different callsign: the model is guessing from context ("Kilo November, cleared
        )
        # for takeoff" is not the aircraft that happens to be at the holding point)
    elif callsign in near and not phonetic.supported(callsign, text):
        callsign = (
            None  # on the roster but never heard on the radio, and the words do not support it: do not snap to it
        )
    callsign = phonetic.validate(callsign, text, known)
    if callsign is None and role != "mentioned":
        callsign = phonetic.fallback(text, known)
    if callsign and len(callsign) == 3 and callsign not in spelled:
        near_runs = [
            h for h in spelled if len(h) == 3 and h[0] in phonetic.CALLSIGN_FIRST and hamming(h, callsign) == 1
        ]
        if len(near_runs) == 1:
            callsign = near_runs[
                0
            ]  # the words clearly spell "CDK": that is the aircraft, not the known CDJ one letter away
    if callsign and len(callsign) == 2:  # a short form: expand it when exactly one known aircraft ends so
        ext = [k for k in known if k.endswith(callsign)]
        callsign = ext[0] if len(ext) == 1 else callsign
    elif callsign and len(callsign) < 2:
        callsign = None  # a lone letter ("Charlie") is not a callsign
    heard, match = mention.get("heard"), "exact"
    if callsign and not spelled:
        match = "context"  # no callsign in the words (a short reply): linked to the aircraft by context
    elif callsign and callsign not in spelled and callsign in known:
        match = "snapped"  # one letter off what was said (a close call), e.g. spoken CYU -> CAU
    clean = bool(callsign) and len(callsign) == 3 and callsign[0] in phonetic.CALLSIGN_FIRST and callsign in spelled
    if callsign and callsign not in known and not clean:
        heard = heard or callsign
        callsign = phonetic.closest(callsign, list(known))
        match = "snapped" if callsign else "none"
    elif callsign:
        letters = [c.letters for c in phonetic.candidates(text)]
        if callsign not in letters and any(len(c) == 2 and callsign.endswith(c) for c in letters):
            match = "short_form"
    else:
        match = "none"
    out = {"callsign": callsign, "role": role, "heard": heard, "match": match}
    sighting = transponder.match(roster, callsign) if callsign else None
    if callsign:
        out["confirmed"] = bool(sighting)
    if sighting and role != "mentioned":
        keys = (
            ("age_s", "stale")
            if sighting.get("stale")
            else ("alt_ft", "trend", "on_ground", "status", "lat", "lon", "dist_nm", "age_s")
        )
        out["xpdr"] = {k: sighting[k] for k in keys if sighting.get(k) is not None}
    return out


def complete_transmissions(
    transmissions: list[dict], pieces: list[dict], row: dict, radio: dict, near: dict, roster: list[dict]
) -> None:
    """Checked-and-complete the model's transmissions: resolved aircraft, fallbacks for position/altitude,
    numbering, audio ranges."""
    for n, transmission in enumerate(transmissions, 1):
        transmission["n"] = n
        transmission["airport"] = {k: (transmission.get("airport") or {}).get(k) for k in schema.AIRPORT_KEYS}
        for message in transmission["messages"]:
            seen, planes = set(), []
            for mention in message.get("aircraft") or []:
                resolved = resolve_aircraft(mention, message["text"], radio, near, roster)
                if (resolved["callsign"], resolved["role"]) not in seen:
                    seen.add((resolved["callsign"], resolved["role"]))
                    planes.append(resolved)
            if (
                not planes and transmission.get("speaker") != "unknown"
            ):  # the model named nobody: one clearly spelled callsign still counts
                callsign = phonetic.fallback(message["text"], radio | near)
                if callsign:
                    role = "sender" if transmission.get("speaker") == "aircraft" else "addressee"
                    planes.append(
                        resolve_aircraft({"callsign": callsign, "role": role}, message["text"], radio, near, roster)
                    )
            message["aircraft"] = planes
            if not message.get("position_point"):
                message["position_point"] = waypoints.fallback(
                    message["text"]
                )  # an unambiguous spelled point the LLM left blank
            if message.get("altitude_ft") is None:
                alts = set(hebrew_numbers.altitudes(message["text"]))
                if len(alts) == 1:  # exactly one standard altitude was said
                    message["altitude_ft"] = float(alts.pop())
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
    schema.set_audio_ranges(timed, transmissions, float(row.get("duration_s") or 0))


def resolve_updates(raw: list[dict], transmissions: list[dict]) -> list[dict]:
    """Keep the state proposals that belong to an aircraft this clip really concerns (sender or addressee after the
    callsign checks): a proposal for a callsign that did not survive them is a mis-hearing:
    moved to the nearest concerned aircraft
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
    for update in raw:
        callsign = norm_callsign(update.get("callsign"))
        snapped = callsign not in concerned
        if snapped:
            callsign = phonetic.closest(callsign, list(concerned)) if callsign else None
        if not callsign or update.get("state") not in acft.STATES or (snapped and callsign in own):
            continue
        if not snapped:
            own.add(callsign)
        update = {
            **update,
            "callsign": callsign,
            "messages": [k for k in update.get("messages") or [] if 1 <= k <= n_msgs],
        }
        texts = [msgs[k - 1]["text"] for k in update["messages"]] or [
            m["text"] for m in msgs if any(a["callsign"] == callsign for a in m["aircraft"])
        ]
        ahead = next((leg for tx in texts if (leg := acft.sequenced_behind(tx))), None)
        if ahead and (fix := acft.behind(ahead, update["state"])) and (FIRED.update(["sequence"]) or CORRECTIONS):
            # "number two, traffic ahead of you on final": the traffic is on final, this aircraft one leg behind it
            update = {
                **update,
                "state": fix,
                "reason": f"sequenced behind traffic on {ahead} (model said {update['state']}); "
                f"{update.get('reason') or ''}",
            }
        if (
            update.get("circuit_side")
            and not acft.side_said(update["circuit_side"], texts)
            and (FIRED.update(["side"]) or CORRECTIONS)
        ):
            update = {**update, "circuit_side": None}  # not said: the airport's default side
        out[callsign] = update
    return list(out.values())


def fallback_transmissions(pieces: list[dict]) -> list[dict]:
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
