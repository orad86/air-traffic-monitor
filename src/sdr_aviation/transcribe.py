"""Speech-to-text for one transmission (OpenAI)."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .config import ROOT


def client():
    from openai import OpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is empty. Put your key in .env")
    return OpenAI()


def build_prompt() -> str:
    """Vocabulary hint only. No example callsigns: on weak audio the model tends to echo or invent what the prompt shows."""
    return (
        "תעבורת רדיו של בקרת תעופה בשדה התעופה הרצליה (LLHZ), בעברית עם מונחים באנגלית. "
        "Herzliya tower and VFR aircraft: runway 10 / 28, downwind, base, final, touch and go, full stop, "
        "circuit, traffic, wind, QNH, taxi, holding point."
    )


def log_usage(kind: str, model: str, **extra) -> None:
    path = ROOT / "data/log/usage.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kind": kind, "model": model, **extra}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def transcribe(wav: Path, cfg: dict, api=None) -> str:
    api = api or client()
    model = os.environ.get("TRANSCRIBE_MODEL", "gpt-4o-transcribe")
    with open(wav, "rb") as f:
        r = api.audio.transcriptions.create(
            model=model, file=f, language=cfg["transcribe"]["language"],
            prompt=build_prompt(), response_format="json")
    log_usage("transcribe", model, audio=str(wav))
    return r.text.strip()
