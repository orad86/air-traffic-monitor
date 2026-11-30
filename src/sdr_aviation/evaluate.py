"""Measure transcription quality against hand-typed labels (word error rate)."""
from __future__ import annotations

import io
import json
import os
import re
import wave
from pathlib import Path

import numpy as np

from .config import ROOT
from . import audio
from .phonetic import letter_for
from .transcribe import build_prompt, client

LABELS = ROOT / "data/eval/labels.jsonl"


_DIGITS = {"אפס": "0", "אחד": "1", "אחת": "1", "שתיים": "2", "שניים": "2", "שתי": "2", "שלוש": "3", "שלושה": "3",
           "ארבע": "4", "ארבעה": "4", "חמש": "5", "חמישה": "5", "שש": "6", "שישה": "6", "שבע": "7", "שבעה": "7",
           "שמונה": "8", "תשע": "9", "תשעה": "9"}
_HUNDREDS = {"מאה": 100, "מאתיים": 200, "מאתים": 200}


def _numbers(toks: list[str]) -> list[str]:
    """Spoken Hebrew numbers -> digits: "אחד אפס" -> "10", "אלף מאתיים" -> "1200", "שלוש מאות" -> "300"."""
    out: list[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t == "אלף":
            val, i = 1000, i + 1
            if i < len(toks) and toks[i] in _HUNDREDS:
                val, i = val + _HUNDREDS[toks[i]], i + 1
            elif i + 1 < len(toks) and toks[i] in _DIGITS and toks[i + 1] == "מאות":
                val, i = val + int(_DIGITS[toks[i]]) * 100, i + 2
            out.append(str(val))
        elif t in _DIGITS and i + 1 < len(toks) and toks[i + 1] == "מאות":
            out.append(str(int(_DIGITS[t]) * 100))
            i += 2
        elif t in _DIGITS:
            digits = ""
            while i < len(toks) and toks[i] in _DIGITS:
                digits += _DIGITS[toks[i]]
                i += 1
            out.append(digits)
        else:
            out.append(t)
            i += 1
    return out


def words(text: str) -> list[str]:
    """Lower-case words. Phonetic-alphabet runs become letters ("Charlie Sierra November" -> "csn"); spoken numbers become digits."""
    text = text.lower().replace("'", "").replace("\u2019", "").replace("\u05f3", "")   # keep צ'רלי in one piece
    toks = re.sub(r"[^\w\s]", " ", text.replace("-", " ")).split()
    out: list[tuple[str, bool]] = []                    # (word, is_letter_run)
    for t in _numbers(toks):
        L = letter_for(t) if not t.isdigit() else None
        if L and out and out[-1][1]:
            out[-1] = (out[-1][0] + L.lower(), True)
        elif L:
            out.append((L.lower(), True))
        else:
            out.append((t, False))
    return [w for w, _ in out]


def wer(ref: str, hyp: str) -> float:
    r, h = words(ref), words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[-1] / len(r)


def load_labels(path: Path = LABELS) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, filter(None, path.read_text(encoding="utf-8").splitlines()))}


def save_label(entry: dict, text: str, path: Path = LABELS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": entry["id"], "audio": entry["audio"], "text": text}, ensure_ascii=False) + "\n")


def _norm_level(x: np.ndarray, sr: int) -> np.ndarray:
    return np.clip(x / (np.percentile(np.abs(x), 99.5) + 1e-9) * 0.7, -1, 1)


def _prep(x: np.ndarray, sr: int) -> np.ndarray:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    X[(f < 300) | (f > 3400)] = 0
    y = np.fft.irfft(X, len(x))
    return np.clip(y / (np.percentile(np.abs(y), 99.5) + 1e-9) * 0.7, -1, 1)


def _wav_file(path: Path, prep):
    if not prep:
        return open(path, "rb")
    fn = _prep if prep is True else _norm_level
    with wave.open(str(path)) as w:
        sr, x = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes((fn(x, sr) * 32767).astype("<i2").tobytes())
    b.seek(0)
    b.name = "a.wav"
    return b


def to_tmp(x, sr) -> Path:
    import tempfile

    f = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    f.write(audio.to_wav_bytes(x, sr).getvalue())
    f.close()
    return Path(f.name)


VARIANTS = {
    "current":        dict(model=None, language="he", prompt=True, prep=False),
    "no-prompt":      dict(model=None, language="he", prompt=False, prep=False),
    "auto-language":  dict(model=None, language=None, prompt=True, prep=False),
    "filtered":       dict(model=None, language="he", prompt=True, prep=True),
    "split-0.5s":     dict(model=None, language="he", prompt=True, prep=False, split=0.5),
    "split-0.3s":     dict(model=None, language="he", prompt=True, prep=False, split=0.3),
    "loudness-only":  dict(model=None, language="he", prompt=True, prep="level"),
    "mini":           dict(model="gpt-4o-mini-transcribe", language="he", prompt=True, prep=False),
}


def run_variant(path: Path, v: dict, api=None) -> str:
    api = api or client()
    if v.get("split"):
        x, sr = audio.read_wav(path)
        parts = audio.split_on_pauses(x, sr, gap_s=v["split"])
        one = dict(v, split=None)
        out = []
        for p in parts:
            tmp = to_tmp(p, sr)
            try:
                out.append(run_variant(tmp, one, api))
            finally:
                tmp.unlink(missing_ok=True)
        return " ".join(t for t in out if t)
    kw = {"model": v["model"] or os.environ.get("TRANSCRIBE_MODEL", "gpt-4o-transcribe")}
    if v.get("language"):
        kw["language"] = v["language"]
    if v.get("languages"):                  # gpt-transcribe: list of expected languages instead of `language`
        kw["languages"] = v["languages"]
    if v.get("keywords"):                   # gpt-transcribe: literal terms that may appear
        kw["keywords"] = v["keywords"]
    if v.get("prompt"):
        kw["prompt"] = v["prompt"] if isinstance(v["prompt"], str) else build_prompt()
    with _wav_file(path, v["prep"]) as f:
        return api.audio.transcriptions.create(file=f, **kw).text.strip()


def evaluate(root: Path = ROOT, variants: dict | None = None, api=None) -> dict[str, float]:
    labels = load_labels(root / "data/eval/labels.jsonl")
    out = {}
    for name, v in (variants or VARIANTS).items():
        scores = [wer(l["text"], run_variant(root / l["audio"], v, api)) for l in labels.values()]
        out[name] = sum(scores) / len(scores) if scores else float("nan")
    return out
