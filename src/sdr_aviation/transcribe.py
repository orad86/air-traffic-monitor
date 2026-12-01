"""Speech-to-text for one transmission (OpenAI)."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .config import ROOT


def llm_client(cfg: dict | None = None):
    """OpenAI client for the analysis step: cloud, or a local llama-server (OpenAI-compatible)."""
    if cfg and cfg.get("picture", {}).get("backend") == "llama-server":
        from openai import OpenAI

        return OpenAI(base_url=cfg["picture"]["llama_url"], api_key="local", timeout=180)
    return client()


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


def _local(wav: Path, cfg: dict) -> str:
    """whisper.cpp server (/inference): offline, runs the Hebrew model."""
    import httpx

    t = cfg["transcribe"]
    with open(wav, "rb") as f:
        r = httpx.post(t["whisper_url"].rstrip("/") + "/inference", timeout=300,
                       files={"file": (wav.name, f, "audio/wav")},
                       data={"language": t["language"], "response_format": "json", "temperature": "0",
                             "prompt": build_prompt()})
    r.raise_for_status()
    return r.json().get("text", "").strip()


def transcribe(wav: Path, cfg: dict, api=None) -> str:
    if api is None and cfg["transcribe"].get("backend") == "whisper-server":
        text = _local(wav, cfg)
        log_usage("transcribe", "whisper-server", audio=str(wav))
        return text
    api = api or client()
    model = os.environ.get("TRANSCRIBE_MODEL", "gpt-4o-transcribe")
    with open(wav, "rb") as f:
        r = api.audio.transcriptions.create(
            model=model, file=f, language=cfg["transcribe"]["language"],
            prompt=build_prompt(), response_format="json")
    log_usage("transcribe", model, audio=str(wav))
    return r.text.strip()
