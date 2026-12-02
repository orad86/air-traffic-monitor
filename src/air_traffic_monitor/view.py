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
    """A datetime from an ISO time string."""
    return datetime.fromisoformat(ts)


def age_s(iso: str, now: datetime) -> float:
    """Seconds from an ISO time to now."""
    return (now - parse_time(iso)).total_seconds()


def leg(plane: dict, now: datetime) -> tuple[str | None, float | None]:
    """(state now, progress along its leg) from the stored state: a confirmed leg keeps moving from when the aircraft
    entered it (leg_ts), so a repeated "final" does not put it back at the start of final."""
    age = age_s(plane["state_ts"], now)
    state, frac = acft.leg_progress(plane["state"], age)
    if state == plane["state"] and frac is not None and plane.get("leg_ts"):
        in_leg = age_s(plane["leg_ts"], parse_time(plane["state_ts"])) + age
        frac = min(MAX_LEG_PROGRESS, max(frac, in_leg / acft.LEG_S[state]))
    return state, frac


def rank(plane: dict, now: datetime) -> float | None:
    """How far along the landing circuit the aircraft is now (aircraft.rank), None when outside it or stale."""
    if not (plane.get("state") and plane.get("state_ts")) or age_s(plane["state_ts"], now) >= acft.STALE_S:
        return None
    return acft.rank(*leg(plane, now))


def ahead(aircraft: dict[str, dict], callsign: str, now: datetime) -> list[str]:
    """The other aircraft in the circuit now, nearest to landing first: "number N" means the first N-1 of them land
    before `callsign`, wherever the words put it (they may put it too far along)."""
    out = [(place, c) for c, a in aircraft.items() if c != callsign and (place := rank(a, now)) is not None]
    return [c for _, c in sorted(out, reverse=True)]


def sequence(shown: list[dict], locate: Locate) -> None:
    """The landing sequence on the map: an aircraft told "number two" follows the aircraft ahead of it. While that one
    is still in the circuit the follower is drawn behind it (it cannot overtake on the map); once it has landed the
    follower moves up: number two becomes number one."""
    by_callsign = {a["callsign"]: a for a in shown}
    for plane in sorted(shown, key=lambda a: a.get("_rank") if a.get("_rank") is not None else -1, reverse=True):
        number = plane.get("seq")
        if not number:
            continue
        if not acft.clearance_fits("number", plane.get("phase")):
            continue
        lead = by_callsign.get(plane.get("follows") or "")
        landed = plane.get("follows") and (lead is None or acft.landed(lead.get("phase")))
        floor = acft.rank(plane.get("state"), 0.0)  # where its own last report put it: never drawn behind that
        if lead is not None and lead.get("_rank") is not None and floor is not None and lead["_rank"] <= floor:
            lead = None  # the aircraft it "follows" is behind it: a wrong link
        if landed:
            number = max(1, number - 1)  # the aircraft ahead has landed: one place up
        plane["sequence"] = f"number {number}" + (
            f" behind {lead['callsign']}" if lead is not None and not landed else ""
        )
        if acft.sequence_number(plane.get("clearance")):
            plane.pop("clearance")  # the sequence line replaces a stale "number two"
        mine = plane.get("_rank")
        if (
            lead is not None
            and not landed
            and lead.get("_rank") is not None
            and mine is not None
            and mine > lead["_rank"] - MIN_RANK_GAP
        ):
            to = max(lead["_rank"] - MIN_RANK_GAP, floor if floor is not None else 0.0)
            leg, frac = acft.from_rank(to)  # keep it behind the aircraft it follows
            pos = locate(plane, acft.STATE_ZONE[leg], frac=frac)
            plane["phase"], plane["state_projected"], plane["state_conf"], plane["_rank"] = leg, leg, "low", to
            plane["flags"] = [*plane.get("flags", []), f"behind {lead['callsign']}"]
            if pos:
                plane["zone"], plane["lat"], plane["lon"] = acft.STATE_ZONE[leg], pos[0], pos[1]


def project(plane: dict, now: datetime, locate: Locate) -> None:
    """Show the state the aircraft is most likely in now (see aircraft.project), with low confidence, and where on that
    state's leg it probably is: an aircraft on downwind moves along downwind over the time a downwind takes, then turns
    base, instead of standing on one point until the next message."""
    if not (plane.get("state") and plane.get("state_ts")):
        return
    age = age_s(plane["state_ts"], now)
    shown, why = acft.project(plane["state"], age)
    if why:
        plane["state_projected"], plane["phase"], plane["state_conf"] = shown, shown, "low"
        plane["flags"] = [*plane.get("flags", []), why]
        for key in ("point", "position_label"):
            plane.pop(key, None)
        if not acft.clearance_fits(plane.get("clearance"), shown):
            plane.pop("clearance", None)
        if acft.on_ground(shown):
            plane.pop("altitude_ft", None)  # projected onto the ground (rollout, taxiing): its last altitude is gone
    if plane.get("point") or (not why and plane.get("pos_src") == "adsb"):
        return  # a reported point, or a measured position
    _, frac = leg(plane, now) if shown != "unknown" else (None, None)
    plane["_rank"] = acft.rank(shown, frac) if age < acft.STALE_S else None
    zone = acft.STATE_ZONE.get(shown)
    if frac is None and not why:
        return  # not a leg (parked, holding, level): stays where it was put
    pos = locate(plane, zone, frac=frac) if zone else None
    if pos:
        plane["zone"], plane["lat"], plane["lon"] = zone, pos[0], pos[1]
        # dead reckoning along the expected path: the ring stays about 1 km instead of growing with the age of the words
        plane["pos_ts"] = max(parse_time(plane["state_ts"]), now - timedelta(seconds=DEAD_RECKONING_S)).isoformat()
        if why:  # the projected state changed; moving along the same leg does not change air/ground
            plane["on_ground"] = acft.on_ground(shown)
    else:  # unknown: do not draw it where it was minutes ago
        for key in ("zone", "lat", "lon", "pos_ts", "circuit_side"):
            plane.pop(key, None)


def merge_transponder(plane: dict, sighting: dict, now: datetime) -> None:
    """Transponder facts over the radio's: air/ground and altitude from a sighting newer than the evidence for the state
    (an older one says nothing about what happened since), ADS-B position, type."""
    seen_at = now - timedelta(seconds=sighting["age_s"])
    seen = seen_at.isoformat(timespec="seconds")
    plane["xpdr"] = {
        k: sighting[k]
        for k in ("alt_ft", "trend", "on_ground", "status", "lat", "lon", "dist_nm", "age_s", "stale")
        if sighting.get(k) is not None
    }
    state = plane.get("state_projected") or plane.get("state")
    # an older sighting says nothing new (compared to the second, like the stored times)
    newer = not plane.get("state_ts") or int(seen_at.timestamp()) > int(parse_time(plane["state_ts"]).timestamp())
    shown, why = acft.infer(state, sighting.get("status"), sighting.get("trend")) if state and newer else (state, None)
    if why:
        # Between messages the transponder moved the aircraft on: said holding, now airborne (it took off), or said
        # downwind, now on the ground (it landed). Show what the transponder implies, with low confidence, and do not
        # draw the position from the old words.
        plane["state_inferred"], plane["phase"], plane["state_conf"] = shown, shown, "low"
        plane["flags"] = [*plane.get("flags", []), why]
        for key in ("zone", "point", "lat", "lon", "pos_ts", "position_label", "circuit_side"):
            plane.pop(key, None)
        plane["radio_conflict"] = True
    if newer:  # air/ground and altitude only from a sighting taken after the evidence for the state
        if sighting.get("status"):
            plane["on_ground"] = sighting["status"] == "ground"
        if sighting.get("status") == "ground":
            plane.pop("altitude_ft", None)
        elif sighting.get("alt_ft") is not None and not sighting.get("stale"):
            plane["altitude_ft"] = sighting["alt_ft"]
    if sighting.get("lat") is not None and not sighting.get("stale"):
        plane["lat"], plane["lon"], plane["pos_ts"], plane["pos_src"] = sighting["lat"], sighting["lon"], seen, "adsb"
        plane.pop("position_label", None)
    if sighting.get("type") and not plane.get("aircraft_type"):
        plane["aircraft_type"] = sighting["type"]


def ring(plane: dict, now: datetime) -> dict:
    """pos_unc_m: how far from its drawn position the aircraft may be,
    growing with the time since the evidence for it."""
    if plane.get("lat") is not None and plane.get("pos_ts") and plane.get("pos_src") != "adsb":
        plane["pos_unc_m"] = round(
            acft.uncertainty_m(
                plane.get("state_projected") or plane.get("state") or plane.get("phase"),
                age_s(plane["pos_ts"], now),
            )
        )
    return plane


def aircraft_list(
    aircraft: dict[str, dict], roster: list[dict], covered: bool, now: datetime, window_s: float, locate: Locate
) -> list[dict]:
    """The aircraft list: everyone with evidence in the last window_s (heard on the radio or seen by the transponder),
    radio facts and transponder facts merged. Each aircraft is shown as it most likely is NOW: its state is projected
    forward when nothing was heard (aircraft.project: downwind -> base -> final -> landing ...; unknown when stale),
    then checked against a recent transponder sighting (aircraft.infer: said holding, now airborne)."""
    out: dict[str, dict] = {}
    for callsign, stored in aircraft.items():
        if stored.get("last_seen") and age_s(stored["last_seen"], now) <= window_s:
            out[callsign] = dict(stored) | {"heard_radio": True, "confirmed": False}
    sightings = {r["callsign"]: r for r in roster}
    for callsign, sighting in sightings.items():
        plane = out.get(callsign) or dict(aircraft.get(callsign) or {"callsign": callsign, "history": []})
        plane["heard_radio"] = bool(plane.get("history")) and callsign in out
        plane["confirmed"] = True
        seen = now - timedelta(seconds=sighting["age_s"])
        if not plane["heard_radio"] or not plane.get("last_seen") or seen > parse_time(plane["last_seen"]):
            plane["last_seen"] = seen.isoformat(timespec="seconds")
        out[callsign] = plane
    shown = []
    for callsign, plane in out.items():
        project(plane, now, locate)
        if callsign in sightings:
            merge_transponder(plane, sightings[callsign], now)
        elif (
            covered and len(plane.get("history") or []) < 2
        ):  # heard once, bursts running, never seen: maybe a mis-hearing,
            plane["state_conf"] = "low"  # listed but not drawn
            plane["flags"] = [*plane.get("flags", []), "heard once, no transponder seen"]
            for key in ("lat", "lon", "pos_ts", "zone", "point", "position_label"):
                plane.pop(key, None)
        radio = aircraft.get(callsign, {}).get("last_seen")
        if (
            callsign not in sightings
            and plane.get("phase") in (None, "unknown")
            and radio
            and age_s(radio, now) >= acft.STALE_S
        ):
            continue  # never seen by the transponder and nothing heard for STALE_S: off the list
        shown.append(plane)
    sequence(shown, locate)
    for plane in shown:
        plane.pop("_rank", None)
    return sorted(shown, key=lambda a: parse_time(a["last_seen"]), reverse=True)
