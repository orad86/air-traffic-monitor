"""Speech-to-text for one transmission (OpenAI)."""
from __future__ import annotations

import json
import os
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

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


PROMPT_ALPHABET = ("צ'רלי, וויסקי, קילו, דלתא, ג'ולייט, סיירה, נובמבר, יאנקי, פוקסטרוט, אוסקר, ויקטור, פאפא, "
                   "גולף, אלפא, ברבו, הוטל, אינדיה, לימה, מייק, רומיאו, טנגו, יוניפורם, זולו, אקו, קוויבק, אקס-ריי")


PROMPT_POINTS = "בצרה, שפיים, אפולוניה, ארנה, הצוק, קאנטרי קלאב, גני עם, פרדס, רוקח, וינגייט, בני דרור"


def build_prompt(callsigns: list[str] | None = None) -> str:
    """Vocabulary and conventions only. No example calls: on weak audio the model echoes or invents what the prompt shows.
    `callsigns` (transponder traffic, only with [transponder] stt_hints) are named as a possible-aircraft list."""
    from .phonetic import callsign_words

    near = (f" מטוסים בקרבת השדה כעת (ייתכן שיוזכרו): {'; '.join(callsign_words(c) for c in callsigns[:6])}." if callsigns else "")
    return (
        "תעבורת רדיו של בקרת תעופה בשדה התעופה הרצליה (LLHZ), בעברית עם מונחים באנגלית. "
        "סימן הקריאה של מטוס הוא שלוש אותיות באלפבית הפונטי, לרוב מתחיל ב'צ'רלי', אבל גם 'דלתא' או 'ברבו' (מסוקים), ולעיתים רחוקות 'אלפא', 'אוסקר' או 'הוטל'; ולפעמים רק שתי האותיות האחרונות. "
        f"האלפבית: {PROMPT_ALPHABET}. "
        f"נקודות דיווח: {PROMPT_POINTS}; בצרה היא נקודת הכניסה והיציאה מהאזור. "
        "מסלול אחד אפס (1-0) או שתיים שמונה (2-8). בהקפה 'עם הרוח' פירושו דאונווינד, וגם בסיס, פיינל. מספר אחד, מספר שתיים. "
        "רוח, המראה, נחיתה, הסעה, הקפה, שמאל, ימין, קיבלתי, חיובי, שלילי, המתן, תיקון, שומעים, קריא חמש, לחץ, אלף מאתיים, "
        "מותר לנחות, מותר להמריא, נקודת המתנה, QNH. Herzliya tower and VFR aircraft." + near
    )


def log_usage(kind: str, model: str, **extra) -> None:
    path = ROOT / "data/log/usage.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kind": kind, "model": model, **extra}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _local(wav: Path, cfg: dict, callsigns: list[str] | None = None) -> str:
    """whisper.cpp server (/inference): offline, runs the Hebrew model."""
    import httpx

    t = cfg["transcribe"]
    with open(wav, "rb") as f:
        r = httpx.post(t["whisper_url"].rstrip("/") + "/inference", timeout=300,
                       files={"file": (wav.name, f, "audio/wav")},
                       data={"language": t["language"], "response_format": "json", "temperature": "0",
                             "prompt": build_prompt(callsigns)})
    r.raise_for_status()
    return r.json().get("text", "").strip()


def transcribe_clip(wav: Path, cfg: dict, api=None, callsigns: list[str] | None = None, one=None) -> tuple[str, dict]:
    """Transcribe every call of a clip: (text, extra log fields).

    A clip can hold several transmissions (the squelch stays open through pauses) and the model then transcribes only one
    of them, a different one each run. So the clip is cut at the pauses (audio.split_calls), each call is transcribed
    on its own request, and a call that comes back empty or nearly so is retried (piece_retries times, keeping the
    longest). Texts are joined in time order, one call per line. A call that is still empty after the retries is
    counted in `incomplete`, so a possible miss is visible in the log instead of silent."""
    from concurrent.futures import ThreadPoolExecutor

    from . import audio

    t = cfg["transcribe"]
    one = one or (lambda p: transcribe(p, cfg, api, callsigns))
    try:
        x, sr = audio.read_wav(wav)
    except (EOFError, wave.Error):                         # not a readable WAV: nothing to cut, transcribe the file as it is
        return one(wav).strip(), {}
    pieces = audio.split_calls(x, sr, t.get("split_gap_s", 0.6)) if t.get("split_calls", True) else [(x, len(x) / sr)]
    retries = int(t.get("piece_retries", 2))

    def run(item: tuple[np.ndarray, float]) -> tuple[str, int]:
        piece, speech = item
        path = wav if len(pieces) == 1 else audio.write_tmp(piece, sr)
        try:
            text, tries = one(path), 1
            while len(text.split()) <= 1 and speech >= 0.5 and tries <= retries:     # a call this long is never one word
                again, tries = one(path), tries + 1
                text = again if len(again.split()) > len(text.split()) else text
            return text.strip(), tries
        finally:
            if path != wav:
                path.unlink(missing_ok=True)

    with ThreadPoolExecutor(min(4, len(pieces))) as ex:
        done = list(ex.map(run, pieces))
    text = "\n".join(tx for tx, _ in done if tx)
    if len(pieces) == 1 and done[0][1] == 1:
        return text, {}
    starts = np.cumsum([0] + [len(p) for p, _ in pieces[:-1]]) / sr
    return text, {"pieces": [{"start_s": round(float(s), 2), "speech_s": round(sp, 2), "text": tx, "attempts": a}
                             for s, (_, sp), (tx, a) in zip(starts, pieces, done)],
                  "incomplete": sum(1 for tx, _ in done if not tx)}


def transcribe(wav: Path, cfg: dict, api=None, callsigns: list[str] | None = None) -> str:
    if api is None and cfg["transcribe"].get("backend") == "whisper-server":
        text = _local(wav, cfg, callsigns)
        log_usage("transcribe", "whisper-server", audio=str(wav))
        return text
    api = api or client()
    model = os.environ.get("TRANSCRIBE_MODEL", "gpt-4o-transcribe")
    with open(wav, "rb") as f:
        r = api.audio.transcriptions.create(
            model=model, file=f, language=cfg["transcribe"]["language"],
            prompt=build_prompt(callsigns), response_format="json")
    log_usage("transcribe", model, audio=str(wav))
    return r.text.strip()
