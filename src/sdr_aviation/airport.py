"""LLHZ geometry: turn a coarse position (zone relative to the runway) into lat/lon for the map.

Everything is approximate: a runway axis through the ARP plus offsets for circuit legs, apron
and taxiways. Tune the numbers in config.toml [airport].
"""

from __future__ import annotations

import math
import re
from functools import lru_cache

from .config import ROOT
from .storage import read_json

M_PER_NM = 1852.0
CROSSWIND_TURN_M = 800  # past the far end of the runway: where the climb-out turns crosswind
BASE_TURN_M = 1000  # before the threshold: where downwind turns base
CLIMB_OUT_M = 1500  # length of the drawn climb-out (departure) leg
ZONES = [
    "apron",
    "taxiway",
    "holding_point",
    "runway",
    "departure",
    "crosswind",
    "downwind",
    "base",
    "final",
    "inbound",
    "outbound",
    "overhead",
]


class Airport:
    """LLHZ geometry from [airport]: the runway, the circuit legs north of it and where a zone or reporting point is."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.lat, self.lon = cfg["lat"], cfg["lon"]
        self.hdg = cfg["runway_heading_true"]
        self.length = cfg["runway_length_m"]
        self.ids = list(cfg["runway_ids"])
        self.aliases = dict(cfg["runway_aliases"])
        self.circuit_sides = dict(cfg["circuit_sides"])
        self.downwind = cfg["downwind_offset_m"]
        self.apron_south = cfg["apron_side"] == "south"

    # --- runway names -------------------------------------------------
    def norm_runway(self, value) -> str | None:
        """'28', '29L', 'runway 11' -> a configured runway id, else None."""
        if value is None:
            return None
        m = re.search(r"\d{1,2}", str(value))
        if not m:
            return None
        n = str(int(m.group())).zfill(2) if int(m.group()) < 10 else str(int(m.group()))
        n = self.aliases.get(n, n)
        return n if n in self.ids else None

    def _heading(self, runway: str) -> float:
        return self.hdg if runway == self.ids[0] else (self.hdg + 180) % 360

    # --- coordinates --------------------------------------------------
    def _enu(self, east: float, north: float) -> tuple[float, float]:
        lat = self.lat + north / 110570.0
        lon = self.lon + east / (111320.0 * math.cos(math.radians(self.lat)))
        return round(lat, 6), round(lon, 6)

    def runway_line(self) -> list[tuple[float, float]]:
        """The runway centre line as two (lat, lon) ends."""
        h = math.radians(self.hdg)
        e, n = math.sin(h) * self.length / 2, math.cos(h) * self.length / 2
        return [self._enu(-e, -n), self._enu(e, n)]

    def _frame(self, runway: str | None, side: str | None = None):
        """(at, sgn) for a runway: at(along, cross, north) gives lat/lon `along` metres from the runway centre in the
        landing/takeoff direction, `cross` metres to its right and `north` metres further north; sgn is -1 for a
        left-hand circuit, +1 for right-hand."""
        runway_id = self.norm_runway(runway) or self.ids[-1]
        h = math.radians(self._heading(runway_id))
        d = (math.sin(h), math.cos(h))  # along the landing/takeoff direction
        r = (math.cos(h), -math.sin(h))  # to the right of d
        sgn = -1 if (side or self.circuit_sides.get(runway_id, "left")) == "left" else 1

        def at(along: float, cross: float = 0.0, north: float = 0.0):
            return self._enu(d[0] * along + r[0] * cross, d[1] * along + r[1] * cross + north)

        return at, sgn

    def _legs(self, sgn: int) -> dict[str, tuple[tuple[float, float], tuple[float, float]]]:
        """Start and end (along, cross) of each circuit leg: the circuit is a rectangle on the circuit side."""
        half, w = self.length / 2, sgn * self.downwind
        up, back = half + CROSSWIND_TURN_M, -half - BASE_TURN_M  # where crosswind and base are flown
        return {
            "departure": ((half, 0), (half + CLIMB_OUT_M, 0)),
            "crosswind": ((up, 0), (up, w)),
            "downwind": ((up, w), (back, w)),
            "base": ((back, w), (back, 0)),
            "final": ((back, 0), (-half, 0)),
        }

    def circuit(self, runway: str) -> list[tuple[float, float]]:
        """Closed circuit-pattern outline for a runway: take-off leg, crosswind, downwind, base, final."""
        at, sgn = self._frame(runway)
        legs = self._legs(sgn)
        corners = [legs["departure"][0], legs["crosswind"][0], legs["downwind"][0], legs["base"][0], legs["final"][0]]
        return [at(*c) for c in corners] + [at(*legs["final"][1])]

    def locate(
        self,
        zone: str,
        runway: str | None,
        side: str | None = None,
        distance_nm: float | None = None,
        progress: float | None = None,
    ) -> tuple[float, float] | None:
        """lat/lon of a zone. With `progress` (0..1, how far along the leg) a circuit leg is a line, not a point: the
        aircraft moves along it from where the leg starts to where it ends (the outline of circuit())."""
        at, sgn = self._frame(runway, side)
        half = self.length / 2
        south = -1 if self.apron_south else 1
        nm = distance_nm if distance_nm else None
        legs = self._legs(sgn)
        if progress is not None and zone in legs and not (zone == "final" and nm):
            (a0, c0), (a1, c1) = legs[zone]
            f = min(1.0, max(0.0, progress))
            return at(a0 + (a1 - a0) * f, c0 + (c1 - c0) * f)
        if zone == "apron":
            return self._enu(0, 140 * south)
        if zone == "taxiway":
            return self._enu(0, 65 * south)
        if zone == "holding_point":
            return at(-half + 30, 0, 55 * south)  # 30 m in from the threshold, beside the runway on the apron side
        if zone == "runway":
            return at(0)
        if zone == "departure":
            return at(half + (nm or 0.7) * M_PER_NM)
        if zone == "crosswind":
            return at(half + 500, sgn * self.downwind / 2)
        if zone == "downwind":
            return at(0, sgn * self.downwind)
        if zone == "base":
            return at(-half - BASE_TURN_M, sgn * self.downwind)
        if zone == "final":
            return at(-half - (nm or 0.8) * M_PER_NM)
        if zone == "inbound":
            return at(-half - (nm or 4) * M_PER_NM)
        if zone == "outbound":
            return at(half + (nm or 4) * M_PER_NM)
        if zone == "overhead":
            return at(0)
        return None


POINTS_FILE = ROOT / "data/reference/llhz_points.json"


@lru_cache(maxsize=1)
def load_points() -> dict[str, dict]:
    """The VFR reporting points by code (BAZRA, ...): Hebrew and English names, coordinates. Read once;
    do not mutate."""
    return {p["id"]: p for p in read_json(POINTS_FILE)["points"]}
