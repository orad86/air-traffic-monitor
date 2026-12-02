"""Settings: config.toml (every tunable, no defaults in code) and the model names (environment variables)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Radio:
    """The [radio] section: how the dongle is tuned and demodulated."""

    frequency_mhz: float
    gain: float
    ppm: int
    device: int
    sample_rate: int  # audio output rate of the demodulator
    iq_rate: int
    channel_hz: float
    tune_offset_hz: float  # tune the dongle this far below the target (keeps the channel off the DC spike)


MODEL_DEFAULTS = {"transcribe": "gpt-4o-transcribe", "extract": "gpt-5.4-mini"}  # overridden by TRANSCRIBE_MODEL, ...


def load(path: Path | None = None) -> dict:
    """Read config.toml (or the file named by $SDR_CONFIG). Every key is required: code reads cfg[...] directly."""
    with open(path or os.environ.get("SDR_CONFIG") or ROOT / "config.toml", "rb") as f:
        return tomllib.load(f)


def radio(cfg: dict) -> Radio:
    """The [radio] section as a Radio."""
    return Radio(**cfg["radio"])


def model(kind: str) -> str:
    """The OpenAI model for a stage ("transcribe" or "extract"): $TRANSCRIBE_MODEL / $EXTRACT_MODEL,
    else the default."""
    return os.environ.get(f"{kind.upper()}_MODEL") or MODEL_DEFAULTS[kind]
