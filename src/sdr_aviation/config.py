"""Load config.toml into plain dicts with a typed accessor for the radio."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Radio:
    frequency_mhz: float
    gain: float
    ppm: int
    device: int
    sample_rate: int
    backend: str = "iq"          # "iq": own AM demod from raw samples; "rtl_fm": rtl_fm's AM
    iq_rate: int = 240_000
    channel_hz: float = 6_500
    tune_offset_hz: float = 0    # tune the dongle this far below the target (keeps the channel off the DC spike)


def load(path: Path | None = None) -> dict:
    """Read config.toml (or the file named by $SDR_CONFIG, e.g. to switch to local backends)."""
    with open(path or os.environ.get("SDR_CONFIG") or ROOT / "config.toml", "rb") as f:
        return tomllib.load(f)


def radio(cfg: dict) -> Radio:
    return Radio(**cfg["radio"])
