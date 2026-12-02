"""Speech-to-text for one transmission (OpenAI)."""

from __future__ import annotations

import json
import os
import threading
import wave
from datetime import UTC, datetime
from pathlib import Path

from . import config
from .airport import load_points
from .config import ROOT
from .phonetic import LETTER_WORD, callsign_words
from .storage import append_jsonl

OPENAI_TIMEOUT_S = 60  # one stuck request must not hold the single worker thread for the SDK's 10-minute default
MAX_PARALLEL_CALLS = 4  # calls of one clip sent to the speech model at once
MIN_REAL_CALL_S = 0.5  # a call with this much speech is never one word: an empty or one-word answer is retried
USAGE_LOG = ROOT / "data" / "log" / "usage.jsonl"  # one row per paid API call (tests point this elsewhere)


def client():
    """The OpenAI client (needs OPENAI_API_KEY, loaded from .env by the CLI)."""
    from openai import OpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is empty. Put your key in .env")
    return OpenAI(timeout=OPENAI_TIMEOUT_S)


# The prompt vocabulary, generated from the tables so a renamed letter or point cannot drift. The order is part of the
# prompt (most frequent first) and must not change without an eval (tests/test_stt_prompt.py).
_ALPHABET_ORDER = "CWKDJSNYFOVPGABHILMRTUZEQX"
_POINT_ORDER = ("BAZRA", "SFAIM", "APOLN", "ARENA", "HTZUK", "KNTRY", "GNYAM", "PARDS", "ROKCH", "VINGT", "DEROR")
PROMPT_ALPHABET = ", ".join(LETTER_WORD[c] for c in _ALPHABET_ORDER)
PROMPT_POINTS = ", ".join(load_points()[p]["he"] for p in _POINT_ORDER)


def build_prompt(callsigns: list[str] | None = None) -> str:
    """Vocabulary and conventions only. No example calls: on weak audio the model echoes or invents what the prompt
    shows. `callsigns` (transponder traffic, only with [transponder] stt_hints) are named as a possible-aircraft
    list."""
    near = (
        f" מטוסים בקרבת השדה כעת (ייתכן שיוזכרו): {'; '.join(callsign_words(c) for c in callsigns[:6])}."
        if callsigns
        else ""
    )
    return (
        "תעבורת רדיו של בקרת תעופה בשדה התעופה הרצליה (LLHZ), בעברית עם מונחים באנגלית. "
        "סימן הקריאה של מטוס הוא שלוש אותיות באלפבית הפונטי, לרוב מתחיל ב'צ'רלי', אבל גם 'דלתא' או 'ברבו' (מסוקים), "
        f"ולעיתים רחוקות 'אלפא', 'אוסקר' או 'הוטל'; ולפעמים רק שתי האותיות האחרונות. האלפבית: {PROMPT_ALPHABET}. "
        f"נקודות דיווח: {PROMPT_POINTS}; בצרה היא נקודת הכניסה והיציאה מהאזור. "
        "מסלול אחד אפס (1-0) או שתיים שמונה (2-8). בהקפה 'עם הרוח' פירושו דאונווינד, וגם בסיס, פיינל. מספר אחד, "
        "מספר שתיים. רוח, המראה, נחיתה, הסעה, הקפה, שמאל, ימין, קיבלתי, חיובי, שלילי, המתן, תיקון, שומעים, קריא חמש, "
        "לחץ, אלף מאתיים, מותר לנחות, מותר להמריא, נקודת המתנה, QNH. Herzliya tower and VFR aircraft." + near
    )


def log_usage(kind: str, model: str, **extra) -> None:
    """Append one API call to the usage log (one log per machine, also for replays)."""
    append_jsonl(
        USAGE_LOG, {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "kind": kind, "model": model, **extra}
    )


_usage = {"path": None, "day": None, "pos": 0, "count": 0}  # what usage_today() has read so far
_usage_lock = threading.Lock()


def usage_today() -> int:
    """API calls logged today (UTC). Reads only what was appended since the last call: the dashboard asks every poll."""
    path, today = USAGE_LOG, datetime.now(UTC).strftime("%Y-%m-%d")
    with _usage_lock:
        if (_usage["path"], _usage["day"]) != (path, today) or (path.exists() and path.stat().st_size < _usage["pos"]):
            _usage.update(path=path, day=today, pos=0, count=0)  # new day, other file, or the file was rewritten
        if not path.exists():
            return 0
        with open(path, "rb") as f:
            f.seek(_usage["pos"])
            chunk = f.read()
        complete = chunk[: chunk.rfind(b"\n") + 1]  # a line still being written is read next time
        for line in complete.splitlines():
            try:
                _usage["count"] += json.loads(line).get("ts", "").startswith(today)
            except ValueError:
                continue
        _usage["pos"] += len(complete)
        return _usage["count"]


def transcribe_clip(wav: Path, cfg: dict, api=None, callsigns: list[str] | None = None, one=None) -> tuple[str, dict]:
    """Transcribe every call of a clip: (text, extra log fields).

    A clip can hold several transmissions (the squelch stays open through pauses) and the model then transcribes only
    one of them, a different one each run. So the clip is cut at the pauses (audio.split_calls),
    each call is transcribed on its own request, and a call that comes back empty or nearly so is retried
    (piece_retries times, keeping the longest). Texts are joined in time order,
    one call per line. A call that is still empty after the retries is counted in `incomplete`,
    so a possible miss is visible in the log instead of silent."""
    from concurrent.futures import ThreadPoolExecutor

    from . import audio

    settings = cfg["transcribe"]
    one = one or (lambda p: transcribe(p, cfg, api, callsigns))
    try:
        samples, sr = audio.read_wav(wav)
    except (
        EOFError,
        ValueError,
        wave.Error,
    ):  # not a readable 16-bit mono WAV: nothing to cut, transcribe the file as it is
        return one(wav).strip(), {}
    if settings["split_calls"]:
        calls = audio.split_calls(samples, sr, settings["split_gap_s"])
    else:
        calls = [audio.Call(samples, len(samples) / sr, 0.0)]
    retries = int(settings["piece_retries"])
    wps = float(settings["max_words_per_s"])

    def run(call: audio.Call) -> tuple[str, int, str | None]:
        call_audio, speech = call.audio, call.speech_s
        single = len(calls) == 1  # the whole clip: its speech estimate is unreliable, no plausibility check
        ok = (lambda s: True) if single else (lambda s: plausible(s, speech, wps))
        path = wav if single else audio.write_tmp(call_audio, sr)
        try:
            first, tries = one(path), 1
            rejected = None if ok(first) else first  # more words than the speech can hold: an invented call
            text = first if ok(first) else ""
            while (
                len(text.split()) <= 1 and (speech >= MIN_REAL_CALL_S or rejected)
            ) and tries <= retries:  # a call this long is never one word
                again, tries = one(path), tries + 1
                if not ok(again):
                    rejected = rejected or again
                elif len(again.split()) > len(text.split()):
                    text = again
            return text.strip(), tries, (rejected.strip() if rejected and not text else None)
        finally:
            if path != wav:
                path.unlink(missing_ok=True)

    with ThreadPoolExecutor(min(MAX_PARALLEL_CALLS, len(calls))) as pool:
        done = list(pool.map(run, calls))
    text = "\n".join(tx for tx, _, _ in done if tx)
    if len(calls) == 1 and done[0][1] == 1:
        return text, {}
    out = []
    for call, (tx, attempts, dropped) in zip(calls, done):
        piece = {
            "start_s": round(call.start_s, 2),
            "speech_s": round(call.speech_s, 2),
            "text": tx,
            "attempts": attempts,
        }
        if dropped:
            piece["rejected"] = dropped
        out.append(piece)
    return text, {
        "pieces": out,
        "incomplete": sum(1 for tx, _, rej in done if not tx and not rej),
        "rejected": sum(1 for *_, rej in done if rej),
    }


def plausible(text: str, speech_s: float, max_wps: float = 6) -> bool:
    """Can this text have been said in speech_s seconds of speech? A tiny piece of noise comes back from the speech
    model as a whole, well-formed call ("Charlie Golf Mike, make left circuit" from 0.1 s):
    it echoes the vocabulary of the prompt. Real radio speech stays under ~6 words per second; one word of slack."""
    return len(text.split()) <= 1 + max_wps * speech_s


def transcribe(wav: Path, cfg: dict, api=None, callsigns: list[str] | None = None) -> str:
    """One speech-to-text request for a WAV file (Hebrew, vocabulary prompt)."""
    api = api or client()
    model = config.model("transcribe")
    with open(wav, "rb") as f:
        response = api.audio.transcriptions.create(
            model=model,
            file=f,
            language=cfg["transcribe"]["language"],
            prompt=build_prompt(callsigns),
            response_format="json",
        )
    log_usage("transcribe", model, audio=str(wav))
    return response.text.strip()
