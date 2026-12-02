"""Aircraft state: what an aircraft is doing, and which changes of that are physically possible.

Each aircraft is an object with a *state* (taxiing, holding, taking off, climbing, downwind, final, ...). A message does not
overwrite facts: it proposes a state, and the proposal is checked against the previous state:

- reachable: the new state must be reachable from the previous one over the state graph in the time that has passed
  (each edge has a minimum number of seconds). `final -> downwind` is not an edge; `holding -> downwind` takes minutes.
- stale: when nothing was heard from the aircraft (radio or transponder) for `STALE_S`, anything is possible again.
- transponder: a state that needs the aircraft airborne cannot hold while the transponder says it is on the ground, and
  the other way round.

An impossible proposal is not thrown away (the model or the callsign may be right and the history wrong): it is accepted
with low confidence and flagged, so nothing silently jumps. Pure functions, no I/O.
"""
from __future__ import annotations

import heapq

STATES = ("unknown", "parked", "taxiing", "holding", "lined_up", "taking_off", "rollout",
          "climbing", "level", "descending", "inbound", "outbound", "overhead",
          "crosswind", "downwind", "base", "final", "landing")

GROUND_ONLY = {"parked", "taxiing", "holding", "lined_up", "rollout"}        # cannot be airborne
AIR_ONLY = {"climbing", "level", "descending", "inbound", "outbound", "overhead", "crosswind", "downwind", "base", "final"}
# taking_off and landing straddle the runway: compatible with either transponder status

STALE_S = 300           # no evidence for this long: the previous state says nothing any more

# state -> airport zone (the geometry in airport.py places an aircraft by zone)
STATE_ZONE = {"parked": "apron", "taxiing": "taxiway", "holding": "holding_point", "lined_up": "runway", "taking_off": "runway",
              "rollout": "runway", "climbing": "departure", "outbound": "outbound", "inbound": "inbound", "overhead": "overhead",
              "descending": "inbound", "crosswind": "crosswind", "downwind": "downwind", "base": "base", "final": "final",
              "landing": "final"}

# directed edges with the minimum plausible seconds to get from one state to the next
_EDGES: dict[str, dict[str, int]] = {
    "parked":     {"taxiing": 5},
    "taxiing":    {"parked": 10, "holding": 5, "lined_up": 10, "taking_off": 20},
    "holding":    {"taxiing": 5, "lined_up": 10, "taking_off": 15, "parked": 15},
    "lined_up":   {"taking_off": 5, "holding": 5, "taxiing": 10},
    "taking_off": {"climbing": 10, "rollout": 10},
    "rollout":    {"taxiing": 10, "parked": 20, "taking_off": 10, "holding": 15, "lined_up": 15},
    "climbing":   {"level": 90, "outbound": 45, "crosswind": 90, "downwind": 150, "overhead": 90, "inbound": 120, "descending": 120},
    "level":      {"climbing": 5, "descending": 5, "outbound": 10, "inbound": 10, "overhead": 15, "crosswind": 45, "downwind": 90,
                   "base": 90, "final": 90},
    "outbound":   {"level": 30, "climbing": 5, "descending": 60, "inbound": 60},
    "inbound":    {"level": 5, "descending": 5, "overhead": 30, "crosswind": 40, "downwind": 40, "base": 40, "final": 40,
                   "outbound": 20, "climbing": 5},
    "descending": {"level": 5, "inbound": 5, "overhead": 20, "downwind": 40, "base": 40, "final": 45, "climbing": 5, "outbound": 10},
    "overhead":   {"crosswind": 20, "downwind": 25, "base": 40, "level": 10, "outbound": 20, "descending": 10, "inbound": 10,
                   "climbing": 5},
    "crosswind":  {"downwind": 30, "level": 10, "outbound": 15, "climbing": 5, "descending": 10},
    "downwind":   {"base": 30, "final": 40, "level": 10, "outbound": 20, "overhead": 20, "descending": 5, "climbing": 5},
    "base":       {"final": 15, "climbing": 5},                      # a go-around climbs first: no way back to the circuit in seconds
    "final":      {"landing": 20, "climbing": 5},
    "landing":    {"rollout": 5, "climbing": 10},
}


def min_seconds(a: str, b: str) -> float | None:
    """Fewest seconds to get from state a to state b over the graph (shortest path), or None if b cannot be reached."""
    if a == b:
        return 0
    best, heap = {a: 0}, [(0, a)]
    while heap:
        cost, s = heapq.heappop(heap)
        if s == b:
            return cost
        if cost > best.get(s, float("inf")):
            continue
        for n, w in _EDGES.get(s, {}).items():
            if cost + w < best.get(n, float("inf")):
                best[n] = cost + w
                heapq.heappush(heap, (cost + w, n))
    return None


def validate(prev: str | None, prev_age_s: float | None, new: str, status: str | None = None,
             stale_s: float = STALE_S) -> tuple[bool, str | None]:
    """Is it possible that an aircraft in state `prev`, last evidenced `prev_age_s` seconds ago, is now in state `new`?
    `status` is what the transponder says now ("ground" / "airborne" / None). Returns (ok, why not)."""
    if new not in STATES:
        return False, f"unknown state {new!r}"
    if status == "airborne" and new in GROUND_ONLY:
        return False, f"{new}, but the transponder says airborne"
    if status == "ground" and new in AIR_ONLY:
        return False, f"{new}, but the transponder says on the ground"
    if new == "unknown" or not prev or prev == "unknown" or prev_age_s is None or prev_age_s >= stale_s:
        return True, None
    need = min_seconds(prev, new)
    if need is None:
        return False, f"{prev} -> {new} is not a possible move"
    if need > prev_age_s + 5:
        return False, f"{prev} -> {new} takes at least {need:.0f} s, only {prev_age_s:.0f} s passed"
    return True, None


def uncertainty_m(state: str | None, age_s: float) -> float:
    """How far from its last known place an aircraft in this state can be after age_s seconds without evidence: parked
    aircraft hardly move, taxiing ones a few m/s, airborne ones about 45 m/s (90 kt), capped."""
    age = max(0.0, age_s)
    if state == "parked":
        return min(100.0, 40 + 1 * age)
    if state in GROUND_ONLY or state in ("taking_off",):
        return min(500.0, 80 + 5 * age)
    return min(8000.0, 400 + 45 * age)


def from_legacy(phase: str | None, zone: str | None) -> str | None:
    """A state from the old per-message facts (phase + zone), for rows written before aircraft states existed."""
    by_zone = {"apron": "parked", "taxiway": "taxiing", "holding_point": "holding", "runway": "lined_up", "departure": "climbing",
               "crosswind": "crosswind", "downwind": "downwind", "base": "base", "final": "final", "inbound": "inbound",
               "outbound": "outbound", "overhead": "overhead"}
    by_phase = {"parked": "parked", "taxiing": "taxiing", "holding": "holding", "takeoff": "taking_off", "departing": "climbing",
                "inbound": "inbound", "landing": "landing", "airborne": "level"}
    if phase == "circuit":
        return by_zone.get(zone or "") if (zone or "") in ("crosswind", "downwind", "base", "final") else "overhead"
    if phase == "landing" and zone == "final":
        return "final"
    if phase == "takeoff" and zone in ("runway", None):
        return "taking_off"
    return by_phase.get(phase or "") if phase in by_phase and phase != "unknown" else by_zone.get(zone or "")


def infer(state: str | None, status: str | None, trend: str | None) -> tuple[str | None, str | None]:
    """Between messages the transponder keeps talking: (state, why) when it contradicts the stored state, else (state, None).
    Said taxiing/holding but the transponder is airborne: it took off (climbing if it is climbing, else level). Said it was
    flying but the transponder is on the ground: it landed (rollout)."""
    if not state or state == "unknown" or not status:
        return state, None
    if status == "airborne" and state in GROUND_ONLY:
        return ("climbing" if trend == "climbing" else "level"), "transponder says airborne"
    if status == "ground" and state in AIR_ONLY:
        return "rollout", "transponder says on the ground"
    return state, None


# where a state usually leads when nothing more is heard, and after how many seconds (pilots report only some legs)
_NEXT = {"taking_off": ("climbing", 45), "crosswind": ("downwind", 45), "downwind": ("base", 120), "base": ("final", 45),
         "final": ("landing", 60), "landing": ("rollout", 20), "rollout": ("taxiing", 60)}
_KEEPS = {"parked"}                 # a parked aircraft stays parked


def project(state: str | None, age_s: float | None, stale_s: float = STALE_S) -> tuple[str | None, str | None]:
    """The state an aircraft is most likely in now, age_s seconds after its last evidence: (state, why) when that differs
    from the stored state, else (state, None). Circuit legs move on (downwind -> base -> final -> landing -> rollout ->
    taxiing), a takeoff becomes a climb; a state that stays unconfirmed for stale_s becomes unknown: the map must not keep
    drawing an aircraft on final 10 minutes after it was cleared to land."""
    if not state or state == "unknown" or age_s is None or state in _KEEPS:
        return state, None
    s, left = state, age_s
    while s in _NEXT and left >= _NEXT[s][1]:
        left -= _NEXT[s][1]
        s = _NEXT[s][0]
    if left >= stale_s and s not in _KEEPS:
        return "unknown", f"nothing heard for {int(age_s)} s (was {state})"
    return s, (f"was {state} {int(age_s)} s ago, probably {s} now" if s != state else None)


def check_updates(updates: list[dict], stale_s: float = STALE_S) -> list[dict]:
    """Replay a list of state updates ({callsign, state, ts (epoch s), status?}) in time order and report the impossible
    ones: [{callsign, ts, prev, new, why}]. Used to measure how often the history contains an impossible jump."""
    last: dict[str, tuple[str, float]] = {}
    bad = []
    for u in sorted(updates, key=lambda u: u["ts"]):
        prev = last.get(u["callsign"])
        ok, why = validate(prev[0] if prev else None, (u["ts"] - prev[1]) if prev else None, u["state"], u.get("status"), stale_s)
        if not ok:
            bad.append({"callsign": u["callsign"], "ts": u["ts"], "prev": prev[0] if prev else None, "new": u["state"], "why": why})
        last[u["callsign"]] = (u["state"], u["ts"])
    return bad
