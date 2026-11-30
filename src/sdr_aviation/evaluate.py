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
from .phonetic import letter_for
from .transcribe import build_prompt, client

LABELS = ROOT / "data/eval/labels.jsonl"


def words(text: str) -> list[str]:
    """Lower-case words; runs of phonetic-alphabet words become letters ("Charlie Sierra November" -> "csn")."""
    text = text.lower().replace("'", "").replace("\u2019", "").replace("\u05f3", "")   # keep צ'רלי in one piece
    toks = re.sub(r"[^\w\s]", " ", text.replace("-", " ")).split()
    out: list[tuple[str, bool]] = []                    # (word, is_letter_run)
    for t in toks:
        L = letter_for(t)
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


def _prep(x: np.ndarray, sr: int) -> np.ndarray:
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    X[(f < 300) | (f > 3400)] = 0
    y = np.fft.irfft(X, len(x))
    return np.clip(y / (np.percentile(np.abs(y), 99.5) + 1e-9) * 0.7, -1, 1)


def _wav_file(path: Path, prep: bool):
    if not prep:
        return open(path, "rb")
    with wave.open(str(path)) as w:
        sr, x = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes((_prep(x, sr) * 32767).astype("<i2").tobytes())
    b.seek(0)
    b.name = "a.wav"
    return b


VARIANTS = {
    "current":        dict(model=None, language="he", prompt=True, prep=False),
    "no-prompt":      dict(model=None, language="he", prompt=False, prep=False),
    "auto-language":  dict(model=None, language=None, prompt=True, prep=False),
    "filtered":       dict(model=None, language="he", prompt=True, prep=True),
    "mini":           dict(model="gpt-4o-mini-transcribe", language="he", prompt=True, prep=False),
}


def run_variant(path: Path, v: dict, api=None) -> str:
    api = api or client()
    kw = {"model": v["model"] or os.environ.get("TRANSCRIBE_MODEL", "gpt-4o-transcribe")}
    if v["language"]:
        kw["language"] = v["language"]
    if v["prompt"]:
        kw["prompt"] = build_prompt()
    with _wav_file(path, v["prep"]) as f:
        return api.audio.transcriptions.create(file=f, **kw).text.strip()


def evaluate(root: Path = ROOT, variants: dict | None = None, api=None) -> dict[str, float]:
    labels = load_labels(root / "data/eval/labels.jsonl")
    out = {}
    for name, v in (variants or VARIANTS).items():
        scores = [wer(l["text"], run_variant(root / l["audio"], v, api)) for l in labels.values()]
        out[name] = sum(scores) / len(scores) if scores else float("nan")
    return out
