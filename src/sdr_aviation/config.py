"""Load config.toml into plain dicts with a typed accessor for the radio."""
from __future__ import annotations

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


def load(path: Path | None = None) -> dict:
    with open(path or ROOT / "config.toml", "rb") as f:
        return tomllib.load(f)


def radio(cfg: dict) -> Radio:
    return Radio(**cfg["radio"])
