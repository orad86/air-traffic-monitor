"""What the dashboard shows: every aircraft as it most likely is NOW.

Pure functions over the tracker's stored aircraft (nothing here changes the stored state; each works on a copy):
the aircraft list (heard on the radio or seen by the transponder within window_s), each state projected forward when
nothing was heard (aircraft.project: downwind -> base -> final -> landing ...), moved along its circuit leg, checked
against a newer transponder sighting (aircraft.infer), drawn behind the aircraft it follows in the landing sequence,
and given an uncertainty ring.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

from . import aircraft as acft

Locate = Callable[
    ..., "tuple[float, float] | None"
]  # (aircraft, zone, nm=None, frac=None) -> (lat, lon); Tracker._locate
DEAD_RECKONING_S = 15  # a position moved along its leg is "as of" at most this long ago: the ring stays small
MAX_LEG_PROGRESS = 0.95  # a repeated report keeps the aircraft on its leg, never past its end
MIN_RANK_GAP = 0.5  # a follower is drawn at least this far (in circuit legs) behind the aircraft it follows


def parse_time(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def age_s(iso: str, now: datetime) -> float:
    """Seconds from an ISO time to now."""
    return (now - parse_time(iso)).total_seconds()


def leg(ac: dict, now: datetime) -> tuple[str | None, float | None]:
    """(state now, progress along its leg) from the stored state: a confirmed leg keeps moving from when the aircraft
    entered it (leg_ts), so a repeated "final" does not put it back at the start of final."""
    age = age_s(ac["state_ts"], now)
    st, frac = acft.leg_progress(ac["state"], age)
    if st == ac["state"] and frac is not None and ac.get("leg_ts"):
        in_leg = age_s(ac["leg_ts"], parse_time(ac["state_ts"])) + age
        frac = min(MAX_LEG_PROGRESS, max(frac, in_leg / acft.LEG_S[st]))
    return st, frac


def rank(ac: dict, now: datetime) -> float | None:
    """How far along the landing circuit the aircraft is now (aircraft.rank), None when outside it or stale."""
    if not (ac.get("state") and ac.get("state_ts")) or age_s(ac["state_ts"], now) >= acft.STALE_S:
        return None
    return acft.rank(*leg(ac, now))


def ahead(aircraft: dict[str, dict], cs: str, now: datetime) -> list[str]:
    """The other aircraft in the circuit now, nearest to landing first: "number N" means the first N-1 of them land
    before cs, wherever the words put cs itself (they may put it too far along)."""
    out = [(r, c) for c, a in aircraft.items() if c != cs and (r := rank(a, now)) is not None]
    return [c for _, c in sorted(out, reverse=True)]


def sequence(shown: list[dict], locate: Locate) -> None:
    """The landing sequence on the map: an aircraft told "number two" follows the aircraft ahead of it. While that one is
    still in the circuit the follower is drawn behind it (it cannot overtake on the map); once it has landed the
    follower moves up: number two becomes number one."""
    by = {a["callsign"]: a for a in shown}
    for a in sorted(shown, key=lambda a: a.get("_rank") if a.get("_rank") is not None else -1, reverse=True):
        n = a.get("seq")
        if not n:
            continue
        if not acft.clearance_fits("number", a.get("phase")):
            continue
        lead = by.get(a.get("follows") or "")
        landed = a.get("follows") and (
            lead is None or lead.get("phase") in ("rollout", "taxiing", "parked", "unknown", None)
        )
        floor = acft.rank(a.get("state"), 0.0)  # where its own last report put it: never drawn behind that
        if lead is not None and lead.get("_rank") is not None and floor is not None and lead["_rank"] <= floor:
            lead = None  # the aircraft it "follows" is behind it: a wrong link
        if landed:
            n = max(1, n - 1)  # the aircraft ahead has landed: one place up
        a["sequence"] = f"number {n}" + (f" behind {lead['callsign']}" if lead is not None and not landed else "")
        if acft.sequence_number(a.get("clearance")):
            a.pop("clearance")  # the sequence line replaces a stale "number two"
        mine = a.get("_rank")
        if (
            lead is not None
            and not landed
            and lead.get("_rank") is not None
            and mine is not None
            and mine > lead["_rank"] - MIN_RANK_GAP
        ):
            to = max(lead["_rank"] - MIN_RANK_GAP, floor if floor is not None else 0.0)
            leg, frac = acft.from_rank(to)  # keep it behind the aircraft it follows
            pos = locate(a, acft.STATE_ZONE[leg], frac=frac)
            a["phase"], a["state_projected"], a["state_conf"], a["_rank"] = leg, leg, "low", to
            a["flags"] = [*a.get("flags", []), f"behind {lead['callsign']}"]
            if pos:
                a["zone"], a["lat"], a["lon"] = acft.STATE_ZONE[leg], pos[0], pos[1]


def project(ac: dict, now: datetime, locate: Locate) -> None:
    """Show the state the aircraft is most likely in now (see aircraft.project), with low confidence, and where on that
    state's leg it probably is: an aircraft on downwind moves along downwind over the time a downwind takes, then turns
    base, instead of standing on one point until the next message."""
    if not (ac.get("state") and ac.get("state_ts")):
        return
    age = age_s(ac["state_ts"], now)
    shown, why = acft.project(ac["state"], age)
    if why:
        ac["state_projected"], ac["phase"], ac["state_conf"] = shown, shown, "low"
        ac["flags"] = [*ac.get("flags", []), why]
        for k in ("point", "position_label"):
            ac.pop(k, None)
        if not acft.clearance_fits(ac.get("clearance"), shown):
            ac.pop("clearance", None)
    if ac.get("point") or (not why and ac.get("pos_src") == "adsb"):
        return  # a reported point, or a measured position
    _, frac = leg(ac, now) if shown != "unknown" else (None, None)
    ac["_rank"] = acft.rank(shown, frac) if age < acft.STALE_S else None
    zone = acft.STATE_ZONE.get(shown)
    if frac is None and not why:
        return  # not a leg (parked, holding, level): stays where it was put
    pos = locate(ac, zone, frac=frac) if zone else None
    if pos:
        ac["zone"], ac["lat"], ac["lon"] = zone, pos[0], pos[1]
        # dead reckoning along the expected path: the ring stays about 1 km instead of growing with the age of the words
        ac["pos_ts"] = max(parse_time(ac["state_ts"]), now - timedelta(seconds=DEAD_RECKONING_S)).isoformat()
        ac["on_ground"] = acft.on_ground(shown)
    else:  # unknown: do not draw it where it was minutes ago
        for k in ("zone", "lat", "lon", "pos_ts", "circuit_side"):
            ac.pop(k, None)


def merge_transponder(ac: dict, r: dict, now: datetime) -> None:
    """Transponder facts over the radio's: altitude and air/ground while the sighting is recent, ADS-B position, type."""
    seen_at = now - timedelta(seconds=r["age_s"])
    seen = seen_at.isoformat(timespec="seconds")
    ac["xpdr"] = {
        k: r[k]
        for k in ("alt_ft", "trend", "on_ground", "status", "lat", "lon", "dist_nm", "age_s", "stale")
        if r.get(k) is not None
    }
    state = ac.get("state_projected") or ac.get("state")
    # an older sighting says nothing new (compared to the second, like the stored times)
    newer = not ac.get("state_ts") or int(seen_at.timestamp()) > int(parse_time(ac["state_ts"]).timestamp())
    shown, why = acft.infer(state, r.get("status"), r.get("trend")) if state and newer else (state, None)
    if why:
        # Between messages the transponder moved the aircraft on: said holding, now airborne (it took off), or said
        # downwind, now on the ground (it landed). Show what the transponder implies, with low confidence, and do not
        # draw the position from the old words.
        ac["state_inferred"], ac["phase"], ac["state_conf"] = shown, shown, "low"
        ac["flags"] = [*ac.get("flags", []), why]
        for k in ("zone", "point", "lat", "lon", "pos_ts", "position_label", "circuit_side"):
            ac.pop(k, None)
        ac["radio_conflict"] = True
    if r.get("status"):
        ac["on_ground"] = r["status"] == "ground"
    if r.get("status") == "ground":
        ac.pop("altitude_ft", None)
    elif r.get("alt_ft") is not None and not r.get("stale"):
        ac["altitude_ft"] = r["alt_ft"]
    if r.get("lat") is not None and not r.get("stale"):
        ac["lat"], ac["lon"], ac["pos_ts"], ac["pos_src"] = r["lat"], r["lon"], seen, "adsb"
        ac.pop("position_label", None)
    if r.get("type") and not ac.get("aircraft_type"):
        ac["aircraft_type"] = r["type"]


def ring(ac: dict, now: datetime) -> dict:
    """pos_unc_m: how far from its drawn position the aircraft may be, growing with the time since the evidence for it."""
    if ac.get("lat") is not None and ac.get("pos_ts") and ac.get("pos_src") != "adsb":
        ac["pos_unc_m"] = round(
            acft.uncertainty_m(
                ac.get("state_projected") or ac.get("state") or ac.get("phase"),
                age_s(ac["pos_ts"], now),
            )
        )
    return ac


def aircraft_list(
    aircraft: dict[str, dict], roster: list[dict], covered: bool, now: datetime, window_s: float, locate: Locate
) -> list[dict]:
    """The aircraft list: everyone with evidence in the last window_s (heard on the radio or seen by the transponder),
    radio facts and transponder facts merged. Each aircraft is shown as it most likely is NOW: its state is projected
    forward when nothing was heard (aircraft.project: downwind -> base -> final -> landing ...; unknown when stale),
    then checked against a recent transponder sighting (aircraft.infer: said holding, now airborne)."""
    out: dict[str, dict] = {}
    for cs, a in aircraft.items():
        if a.get("last_seen") and age_s(a["last_seen"], now) <= window_s:
            out[cs] = dict(a) | {"heard_radio": True, "confirmed": False}
    by_cs = {r["callsign"]: r for r in roster}
    for cs, r in by_cs.items():
        ac = out.get(cs) or dict(aircraft.get(cs) or {"callsign": cs, "history": []})
        ac["heard_radio"] = bool(ac.get("history")) and cs in out
        ac["confirmed"] = True
        seen = now - timedelta(seconds=r["age_s"])
        if not ac["heard_radio"] or not ac.get("last_seen") or seen > parse_time(ac["last_seen"]):
            ac["last_seen"] = seen.isoformat(timespec="seconds")
        out[cs] = ac
    shown = []
    for cs, ac in out.items():
        project(ac, now, locate)
        if cs in by_cs:
            merge_transponder(ac, by_cs[cs], now)
        elif (
            covered and len(ac.get("history") or []) < 2
        ):  # heard once, bursts running, never seen: maybe a mis-hearing,
            ac["state_conf"] = "low"  # listed but not drawn
            ac["flags"] = [*ac.get("flags", []), "heard once, no transponder seen"]
            for k in ("lat", "lon", "pos_ts", "zone", "point", "position_label"):
                ac.pop(k, None)
        radio = aircraft.get(cs, {}).get("last_seen")
        if cs not in by_cs and ac.get("phase") in (None, "unknown") and radio and age_s(radio, now) >= acft.STALE_S:
            continue  # never seen by the transponder and nothing heard for STALE_S: off the list
        shown.append(ac)
    sequence(shown, locate)
    for ac in shown:
        ac.pop("_rank", None)
    return sorted(shown, key=lambda a: parse_time(a["last_seen"]), reverse=True)
