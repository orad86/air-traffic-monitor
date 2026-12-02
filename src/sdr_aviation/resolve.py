"""Checks on the model's answer for one clip, before anything is applied (pure functions, no state).

- resolve_aircraft: is each callsign the model named supported by the words? A clean spelled callsign is kept even
  if nobody knows it yet; a garbled one is snapped to the one known aircraft it is close to, or dropped.
- complete_transmissions: numbering, resolved aircraft, the position/altitude the words give, audio ranges.
- resolve_updates: keep only state proposals for aircraft the clip really concerns.
- fallback_transmissions: the answer did not reproduce the words: keep every piece as a raw, low-confidence message.
"""

from __future__ import annotations

from . import aircraft as acft
from . import hebrew_numbers, phonetic, schema, transponder, waypoints
from .phonetic import norm_callsign
from .text import hamming


def resolve_aircraft(a: dict, text: str, radio: dict, near: dict, roster: list[dict]) -> dict:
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
        near_runs = [h for h in spelled if len(h) == 3 and h[0] in phonetic.CALLSIGN_FIRST and hamming(h, cs) == 1]
        if len(near_runs) == 1:
            cs = near_runs[0]  # the words clearly spell "CDK": that is the aircraft, not the known CDJ one letter away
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


def complete_transmissions(
    transmissions: list[dict], pieces: list[dict], row: dict, radio: dict, near: dict, roster: list[dict]
) -> None:
    """Checked-and-complete the model's transmissions: resolved aircraft, fallbacks for position/altitude, numbering, audio ranges."""
    for n, t in enumerate(transmissions, 1):
        t["n"] = n
        t["airport"] = {k: (t.get("airport") or {}).get(k) for k in schema.AIRPORT_KEYS}
        for m in t["messages"]:
            seen, ac = set(), []
            for a in m.get("aircraft") or []:
                r = resolve_aircraft(a, m["text"], radio, near, roster)
                if (r["callsign"], r["role"]) not in seen:
                    seen.add((r["callsign"], r["role"]))
                    ac.append(r)
            if (
                not ac and t.get("speaker") != "unknown"
            ):  # the model named nobody: one clearly spelled callsign still counts
                cs = phonetic.fallback(m["text"], radio | near)
                if cs:
                    role = "sender" if t.get("speaker") == "aircraft" else "addressee"
                    ac.append(resolve_aircraft({"callsign": cs, "role": role}, m["text"], radio, near, roster))
            m["aircraft"] = ac
            if not m.get("position_point"):
                m["position_point"] = waypoints.fallback(m["text"])  # an unambiguous spelled point the LLM left blank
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
    schema.set_audio_ranges(timed, transmissions, float(row.get("duration_s") or 0))


def resolve_updates(raw: list[dict], transmissions: list[dict]) -> list[dict]:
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
