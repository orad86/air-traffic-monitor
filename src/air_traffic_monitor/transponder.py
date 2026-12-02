"""Transponder (Mode S / ADS-B) traffic around LLHZ, used as ground truth for transcription and the air picture.

Most local GA has Mode S without ADS-B: the only things heard are address, pressure altitude, the air/ground flag and
sometimes the flight ID (Comm-B) -- no position. So the data is an *identity + altitude + trend* list,
not a map. The few ADS-B aircraft also give a position.

One dongle serves both the voice channel and 1090 MHz: `capture.run_capture` pauses the voice stream for a short burst
(dump1090-fa, fixed gain: tuner auto gain hears nothing at 1090) while the frequency is quiet, and logs each burst to
data/log/YYYY-MM-DD.xpdr.jsonl. `traffic_at(ts)` is the single read path (live, replay, eval): the aircraft heard in
the minutes before `ts`.
"""

from __future__ import annotations

import gzip
import math
import re
import subprocess
import tempfile
import time
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path

from . import storage
from .config import ROOT
from .radio import require_exe, spawned

REGISTRY_PATH = ROOT / "data/reference/4x_aircraft.json"
DB_URL = "https://raw.githubusercontent.com/wiedehopf/tar1090-db/csv/aircraft.csv.gz"
IL_BLOCK = (0x738000, 0x73FFFF)  # ICAO 24-bit addresses allocated to Israel (4X-)
GROUND_ALT_FT = 250  # at or below this and not climbing/descending: on the ground
EARTH_RADIUS_NM = 3440.065
REGISTRY_TIMEOUT_S = 120  # downloading the aircraft database
_REG = re.compile(r"^4X-([A-Z]{3})$")
_FLIGHT = re.compile(r"^4X([A-Z]{3})$")
_AIRLINE_CALL = re.compile(r"^[A-Z]{3}\d")  # ELY221, ISR047: commercial flight, not LLHZ traffic
_AIRLINER = re.compile(
    r"^(A(?:1[89]|2[01]|3[0-5]|38)\d|A2[01]N|B7[0-8]\d|B3[789]M|E[12]\d\d|E\d\dL|CRJ\d|DH8[A-D]|AT[4-7]\d|"
    r"F100|MD\d\d|BCS\d|SU95|IL\d\d|AN\d\d)$"
)  # ICAO type codes of airliners (the registry has the type)


# ---- registry: hex -> registration -----------------------------------------
def build_registry(csv_gz: bytes) -> dict[str, dict]:
    """Israeli rows of the tar1090-db aircraft.csv.gz ("hex;reg;type;flags;description;...")."""
    out: dict[str, dict] = {}
    for line in gzip.decompress(csv_gz).decode("utf-8", "replace").splitlines():
        f = line.split(";")
        if len(f) < 3 or not re.fullmatch(r"[0-9A-Fa-f]{6}", f[0]):
            continue
        if IL_BLOCK[0] <= int(f[0], 16) <= IL_BLOCK[1] and f[1].startswith("4X-"):
            out[f[0].lower()] = {"reg": f[1], "type": f[2] or None}
    return out


def update_registry(path: Path = REGISTRY_PATH, fetch=None) -> int:
    """Download the 4X rows into data/reference/4x_aircraft.json, keeping hand-added ("manual": true) entries."""
    if fetch is None:
        import httpx

        def fetch() -> bytes:
            response = httpx.get(DB_URL, timeout=REGISTRY_TIMEOUT_S, follow_redirects=True)
            response.raise_for_status()
            return response.content

    new = build_registry(fetch())
    manual = {h: v for h, v in _read_registry(path).items() if v.get("manual")}
    doc = {
        "source": DB_URL,
        "updated": datetime.now(UTC).date().isoformat(),
        "aircraft": dict(sorted((new | manual).items())),
    }
    storage.write_json(path, doc, indent=0)
    load_registry.cache_clear()
    return len(doc["aircraft"])


def _read_registry(path: Path) -> dict[str, dict]:
    return storage.read_json(path)["aircraft"] if path.exists() else {}


@lru_cache(maxsize=4)
def load_registry(path: Path = REGISTRY_PATH) -> dict[str, dict]:
    """The 24-bit address -> registration/type registry (data/reference/4x_aircraft.json)."""
    return _read_registry(path)


# ---- one burst on 1090 MHz ---------------------------------------------------
def dump1090_cmd(cfg: dict, out_dir: str) -> list[str]:
    """The dump1090 command line for one burst: fixed gain, JSON written to out_dir."""
    exe = require_exe("dump1090", "dump1090-fa", install="brew install dump1090-fa")
    settings, radio, airport = cfg["transponder"], cfg["radio"], cfg["airport"]
    cmd = [
        exe,
        "--device",
        str(radio["device"]),
        "--lat",
        str(airport["lat"]),
        "--lon",
        str(airport["lon"]),
        "--quiet",
        "--write-json",
        out_dir,
        "--write-json-every",
        "1",
    ]
    if settings["gain"]:
        cmd += ["--gain", str(settings["gain"])]
    if radio["ppm"]:
        cmd += ["--ppm", str(radio["ppm"])]
    return cmd


def burst(cfg: dict, popen=subprocess.Popen, sleep=time.sleep) -> dict:
    """Run dump1090 for dwell_s on 1090 MHz and return its aircraft.json. The dongle must not be in use."""
    with tempfile.TemporaryDirectory() as out_dir:
        with spawned(dump1090_cmd(cfg, out_dir), popen=popen) as proc:
            deadline, step = cfg["transponder"]["dwell_s"], 0.25
            waited = 0.0
            while waited < deadline:
                sleep(step)
                waited += step
                if proc.poll() is not None:
                    raise RuntimeError("dump1090 stopped (is the dongle busy or unplugged?)")
        json_path = Path(out_dir) / "aircraft.json"
        if not json_path.exists():
            raise RuntimeError("dump1090 wrote no aircraft.json (dwell too short?)")
        return storage.read_json(json_path)


# ---- parsing (pure) -------------------------------------------------------------
def dist_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in nautical miles."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_NM * math.asin(math.sqrt(a))


def callsign_for(hex_: str, flight: str, registry: dict) -> tuple[str | None, str | None]:
    """(3-letter callsign, registration). A broadcast flight ID 4XABC wins; otherwise the registry maps the address."""
    reg = (registry.get(hex_) or {}).get("reg")
    match = _FLIGHT.match(flight.upper()) or (_REG.match(reg) if reg else None)
    return (match.group(1) if match else None), reg


def parse(doc: dict, registry: dict, cfg: dict) -> list[dict]:
    """Relevant aircraft of one aircraft.json: Israeli addresses (4X) below max_alt_ft, plus ADS-B visitors within
    radius_nm and below max_alt_ft; airliners (airline flight IDs, airliner types) are dropped. 4X aircraft first,
    most messages first."""
    settings, airport = cfg["transponder"], cfg["airport"]
    out = []
    for raw in doc.get("aircraft", []):
        hex_ = str(raw.get("hex", "")).lower().lstrip("~")
        if not re.fullmatch(r"[0-9a-f]{6}", hex_):
            continue
        alt = raw.get("alt_baro")
        ground = alt == "ground"
        alt_ft = None if ground or not isinstance(alt, (int, float)) else int(alt)
        flight = (raw.get("flight") or "").strip()
        callsign, reg = callsign_for(hex_, flight, registry)
        if _AIRLINE_CALL.match(flight.upper()) or _AIRLINER.match((registry.get(hex_) or {}).get("type") or ""):
            continue  # airliners at Ben Gurion are Mode S too, and have no position to tell them apart
        lat, lon = raw.get("lat"), raw.get("lon")
        distance = dist_nm(airport["lat"], airport["lon"], lat, lon) if lat is not None and lon is not None else None
        israeli = IL_BLOCK[0] <= int(hex_, 16) <= IL_BLOCK[1]
        low = alt_ft is None or alt_ft <= settings["max_alt_ft"]
        if not (low and (israeli or (distance is not None and distance <= settings["radius_nm"] and not ground))):
            continue
        vrate = raw.get("baro_rate", raw.get("geom_rate"))
        out.append(
            {
                k: v
                for k, v in {
                    "hex": hex_,
                    "callsign": callsign,
                    "reg": reg,
                    "type": (registry.get(hex_) or {}).get("type"),
                    "flight": flight or None,
                    "alt_ft": alt_ft,
                    "on_ground": True if ground else None,
                    "vrate": vrate,
                    "squawk": raw.get("squawk"),
                    "lat": lat,
                    "lon": lon,
                    "dist_nm": None if distance is None else round(distance, 1),
                    "msgs": raw.get("messages"),
                    "rssi": raw.get("rssi"),
                    "seen_s": raw.get("seen"),
                    "ga": israeli,
                }.items()
                if v is not None
            }
        )
    return sorted(out, key=lambda e: (not e["ga"], -(e.get("msgs") or 0)))


def scan(cfg: dict, registry: dict | None = None, now: datetime | None = None, **kw) -> dict:
    """One burst: {"ts", "aircraft"}."""
    reg = load_registry() if registry is None else registry
    ts = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    return {"ts": ts, "aircraft": parse(burst(cfg, **kw), reg, cfg)}


# ---- log + lookup ------------------------------------------------------------------
def log_burst(burst: dict, cfg: dict, root: Path = ROOT) -> None:
    """Append one burst ({ts, aircraft}) to the day's .xpdr.jsonl."""
    storage.append_jsonl(storage.day_file(cfg, burst["ts"][:10], storage.XPDR, root), burst)


_cache: dict[Path, tuple[float, int, list[dict]]] = {}


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    stat = path.stat()
    hit = _cache.get(path)
    if hit and hit[0] == stat.st_mtime and hit[1] == stat.st_size:
        return hit[2]
    rows = storage.read_jsonl(path)
    _cache[path] = (stat.st_mtime, stat.st_size, rows)
    return rows


CLIMB_FPM = 300  # a vertical rate at least this big (ft/min) means climbing or descending right now


def _climb(vrate) -> str | None:
    """'climbing' / 'descending' from the instantaneous vertical rate, None when level or unknown."""
    if isinstance(vrate, (int, float)) and abs(vrate) >= CLIMB_FPM:
        return "climbing" if vrate > 0 else "descending"
    return None


def _trend(series: list[tuple[datetime, int]], vrate) -> str | None:
    """Altitude trend: the vertical rate if it says so, else the altitude change over the window (+-100 ft)."""
    if climb := _climb(vrate):
        return climb
    if len(series) >= 2:
        delta = series[-1][1] - series[0][1]
        return "climbing" if delta >= 100 else "descending" if delta <= -100 else "level"
    return None


def status(sighting: dict, climb: str | None = None) -> str | None:
    """'ground' / 'airborne' / None (unknown) from a Mode S sighting. GA has no squat switch: the flag is rarely set,
    so an altitude at field level also means on the ground, unless the aircraft is climbing/descending *right now*
    (`climb`, from the instantaneous vertical rate). The altitude trend over minutes must not be used:
    it still says "descending" for minutes after touchdown."""
    if sighting.get("on_ground"):
        return "ground"
    alt = sighting.get("alt_ft")
    if alt is None:
        return None
    return "ground" if alt <= GROUND_ALT_FT and climb is None else "airborne"


def sighting_status(sighting: dict | None) -> str | None:
    """The air/ground status of a sighting: the one stored with it, else derived from its fields (see status)."""
    if not sighting:
        return None
    return sighting.get("status") or status(sighting)


def _bursts(ts: datetime, window: timedelta, cfg: dict, root: Path) -> list[tuple[datetime, dict]]:
    days = {(ts - window).date().isoformat(), ts.date().isoformat()}
    out = []
    for day in sorted(days):
        for logged in _read(storage.day_file(cfg, day, storage.XPDR, root)):
            burst_ts = datetime.fromisoformat(logged["ts"])
            if ts - window <= burst_ts <= ts:
                out.append((burst_ts, logged))
    return sorted(out, key=lambda x: x[0])


def _window(cfg: dict, window_s: float | None) -> timedelta:
    return timedelta(seconds=window_s or cfg["transponder"]["window_s"])


def traffic_at(ts: datetime | str, cfg: dict, root: Path = ROOT, window_s: float | None = None) -> list[dict]:
    """Aircraft heard in the `window_s` before `ts` (latest sighting each, with age_s, an altitude trend and the
    air/ground status). Works for the present and for any logged past moment, so live runs, replays and eval see the
    same thing."""
    ts = datetime.fromisoformat(ts) if isinstance(ts, str) else ts
    latest: dict[str, tuple[datetime, dict]] = {}
    series: dict[str, list[tuple[datetime, int]]] = {}
    for burst_ts, logged in _bursts(ts, _window(cfg, window_s), cfg, root):
        for sighting in logged["aircraft"]:
            latest[sighting["hex"]] = (burst_ts, sighting)
            if sighting.get("alt_ft") is not None:
                series.setdefault(sighting["hex"], []).append((burst_ts, sighting["alt_ft"]))
    fresh_s = cfg["transponder"]["fresh_s"]
    out = []
    for hex_, (burst_ts, sighting) in latest.items():
        vrate = sighting.get("vrate")
        age = int((ts - burst_ts).total_seconds())
        entry = sighting | {
            "age_s": age,
            "trend": _trend(series.get(hex_, []), vrate),
            "status": status(sighting, _climb(vrate)),
        }
        if age > fresh_s:  # an old sighting still says WHO is around, but no longer where it is or how high
            entry |= {"status": None, "trend": None, "stale": True}
        out.append(entry)
    return sorted(out, key=lambda e: (not e.get("ga"), e["age_s"], -(e.get("msgs") or 0)))


def roster_at(
    ts: datetime | str, cfg: dict, root: Path = ROOT, window_s: float | None = None
) -> tuple[list[dict], bool]:
    """(roster, covered): the aircraft with a callsign heard in the window (default `window_s`; `memory_s` for matching
    callsigns), and whether any burst ran in the last `window_s` at all. The bursts SAMPLE the traffic (a few seconds a
    minute, and Mode S only answers when a radar interrogates): an aircraft can talk for minutes before a burst sees it,
    so the roster confirms and enriches what the radio says, it never proves that someone is absent."""
    if "transponder" not in cfg:
        return [], False
    ts = datetime.fromisoformat(ts) if isinstance(ts, str) else ts
    covered = bool(_bursts(ts, _window(cfg, None), cfg, root))
    return [a for a in traffic_at(ts, cfg, root, window_s) if a.get("callsign")], covered


# ---- views for the LLMs ----------------------------------------------------------------
def callsigns(traffic: list[dict]) -> list[str]:
    """3-letter callsigns of the traffic, 4X aircraft first (order kept)."""
    seen: list[str] = []
    for sighting in traffic:
        if sighting.get("callsign") and sighting["callsign"] not in seen:
            seen.append(sighting["callsign"])
    return seen


def describe(sighting: dict) -> str:
    """One compact line, e.g. 'CWC (C152), airborne, 550 ft climbing, 12s ago'."""
    who = sighting.get("callsign") or sighting.get("flight") or sighting["hex"].upper()
    parts = [who + (f" ({sighting['type']})" if sighting.get("type") else "")]
    alt, air_ground = sighting.get("alt_ft"), sighting.get("status")
    if sighting.get("on_ground"):
        parts.append("on the ground (transponder flag)")
    elif alt is not None:
        word = {"ground": "on the ground (at field level)", "airborne": "airborne"}.get(air_ground)
        parts += [p for p in (word, f"{alt} ft" + (f" {sighting['trend']}" if sighting.get("trend") else "")) if p]
    else:
        parts.append("altitude unknown")
    if sighting.get("dist_nm") is not None:
        parts.append(f"{sighting['dist_nm']} nm from LLHZ (ADS-B)")
    if "age_s" in sighting:
        parts.append(f"{sighting['age_s']}s ago")
    return ", ".join(parts)


def prompt_line(traffic: list[dict], limit: int = 12) -> str:
    """Block for the LLM prompts, or '' when nothing was heard."""
    if not traffic:
        return ""
    return (
        "TRANSPONDER TRAFFIC near LLHZ (Mode S replies; no positions except ADS-B; not every aircraft answers):\n"
        + "\n".join("- " + describe(a) for a in traffic[:limit])
    )


def match(traffic: list[dict], callsign: str | None) -> dict | None:
    """The sighting of a callsign in the traffic, None when it is not there."""
    return next((a for a in traffic if callsign and a.get("callsign") == callsign), None)
