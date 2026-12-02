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
GROUND_ZONES = {"apron", "taxiway", "holding_point", "runway"}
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

    def _heading(self, rid: str) -> float:
        return self.hdg if rid == self.ids[0] else (self.hdg + 180) % 360

    # --- coordinates --------------------------------------------------
    def _enu(self, east: float, north: float) -> tuple[float, float]:
        lat = self.lat + north / 110570.0
        lon = self.lon + east / (111320.0 * math.cos(math.radians(self.lat)))
        return round(lat, 6), round(lon, 6)

    def runway_line(self) -> list[tuple[float, float]]:
        h = math.radians(self.hdg)
        e, n = math.sin(h) * self.length / 2, math.cos(h) * self.length / 2
        return [self._enu(-e, -n), self._enu(e, n)]

    def circuit(self, runway: str) -> list[tuple[float, float]]:
        """Closed circuit-pattern outline for a runway: take-off leg, crosswind, downwind, base, final."""
        rid = self.norm_runway(runway) or self.ids[-1]
        h = math.radians(self._heading(rid))
        d, r = (math.sin(h), math.cos(h)), (math.cos(h), -math.sin(h))
        sgn = -1 if self.circuit_sides.get(rid, "left") == "left" else 1
        half, w = self.length / 2, self.downwind

        def at(along: float, cross: float = 0.0):
            return self._enu(d[0] * along + r[0] * cross, d[1] * along + r[1] * cross)

        return [
            at(half),
            at(half + 800),
            at(half + 800, sgn * w),
            at(-half - 1000, sgn * w),
            at(-half - 1000),
            at(-half),
        ]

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
        rid = self.norm_runway(runway) or self.ids[-1]
        h = math.radians(self._heading(rid))
        d = (math.sin(h), math.cos(h))  # along the landing/takeoff direction
        r = (math.cos(h), -math.sin(h))  # to the right of d
        sgn = -1 if (side or self.circuit_sides.get(rid, "left")) == "left" else 1
        half = self.length / 2
        south = -1 if self.apron_south else 1

        def at(along: float, cross: float = 0.0):
            return self._enu(d[0] * along + r[0] * cross, d[1] * along + r[1] * cross)

        nm = distance_nm if distance_nm else None
        w = sgn * self.downwind
        legs = {
            "departure": ((half, 0), (half + 1500, 0)),
            "crosswind": ((half + 800, 0), (half + 800, w)),
            "downwind": ((half + 800, w), (-half - 1000, w)),
            "base": ((-half - 1000, w), (-half - 1000, 0)),
            "final": ((-half - 1000, 0), (-half, 0)),
        }
        if progress is not None and zone in legs and not (zone == "final" and nm):
            (a0, c0), (a1, c1) = legs[zone]
            f = min(1.0, max(0.0, progress))
            return at(a0 + (a1 - a0) * f, c0 + (c1 - c0) * f)
        if zone == "apron":
            return self._enu(0, 140 * south)
        if zone == "taxiway":
            return self._enu(0, 65 * south)
        if zone == "holding_point":
            e, n = d[0] * -half + d[0] * 30, d[1] * -half + d[1] * 30
            return self._enu(e, n + 55 * south)
        if zone == "runway":
            return at(0)
        if zone == "departure":
            return at(half + (nm or 0.7) * M_PER_NM)
        if zone == "crosswind":
            return at(half + 500, sgn * self.downwind / 2)
        if zone == "downwind":
            return at(0, sgn * self.downwind)
        if zone == "base":
            return at(-half - 1000, sgn * self.downwind)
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
    """The VFR reporting points by code (BAZRA, ...): Hebrew and English names, coordinates. Read once; do not mutate."""
    return {p["id"]: p for p in read_json(POINTS_FILE)["points"]}
