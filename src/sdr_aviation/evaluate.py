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


from .hebrew_numbers import numbers as _numbers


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


_NOT_CALLSIGNS = {"qnh", "vfr", "atc", "ctr", "ifr", "tma", "atis"}


def callsign_runs(text: str) -> list[str]:
    """Callsign-like tokens in a transcript: letter runs (spelled phonetically or typed, e.g. 'csn', 'wk') of 2-3 letters."""
    return [w for w in words(text) if re.fullmatch(r"[a-z]{2,3}", w) and w not in _NOT_CALLSIGNS]


def callsign_recall(ref: str, hyp: str) -> float | None:
    """Share of the reference's callsigns that the hypothesis contains (multiset); None if the reference has none.
    Callsigns barely move WER but are what the picture needs, so they are scored on their own."""
    want, have = callsign_runs(ref), callsign_runs(hyp)
    if not want:
        return None
    hit = 0
    for c in want:
        if c in have:
            have.remove(c)
            hit += 1
    return hit / len(want)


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
    if isinstance(prep, str) and prep != "level":                  # a step string like "denoise+slow:1.25"
        x, sr = audio.read_wav(path)
        buf = audio.to_wav_bytes(audio.apply_steps(x, sr, prep), sr)
        return buf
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
    return audio.write_tmp(x, sr)


VARIANTS = {
    "current":        dict(model=None, language="he", prompt=True, prep=False),
    "no-prompt":      dict(model=None, language="he", prompt=False, prep=False),
    "auto-language":  dict(model=None, language=None, prompt=True, prep=False),
    "filtered":       dict(model=None, language="he", prompt=True, prep=True),
    "split-0.5s":     dict(model=None, language="he", prompt=True, prep=False, split=0.5),
    "split-0.3s":     dict(model=None, language="he", prompt=True, prep=False, split=0.3),
    "slow-0.8x":      dict(model=None, language="he", prompt=True, prep="slow:1.25"),
    "slow-0.65x":     dict(model=None, language="he", prompt=True, prep="slow:1.5"),
    "denoise":        dict(model=None, language="he", prompt=True, prep="denoise"),
    "denoise+slow-0.8x": dict(model=None, language="he", prompt=True, prep="denoise+slow:1.25"),
    "fuse-gpt-5.4":   dict(fuse="gpt-5.4"),
    "calls-0.6s":     dict(calls=0.6),          # transcribe_clip: cut at pauses >= gap, one request per call, empty pieces retried
    "calls-0.4s":     dict(calls=0.4),
    "calls-0.3s":     dict(calls=0.3),
    "calls-0.2s":     dict(calls=0.2),
    "loudness-only":  dict(model=None, language="he", prompt=True, prep="level"),
    "mini":           dict(model="gpt-4o-mini-transcribe", language="he", prompt=True, prep=False),
}


# Demodulator variants: re-demodulate the saved raw IQ (<clip>.cu8) and transcribe with the current settings.
# Only clips captured with save_iq have IQ; `iq-baseline` is the live demodulator, so compare against that.
_T = dict(model=None, language="he", prompt=True, prep=False)
DEMOD_VARIANTS = {
    "iq-baseline":     dict(_T, demod={}),
    "afc":             dict(_T, demod=dict(afc=True)),
    "afc+sync":        dict(_T, demod=dict(afc=True, detector="sync")),
    "afc+sync-4k":     dict(_T, demod=dict(afc=True, detector="sync", channel_hz=4_000)),
    "chan-4k":         dict(_T, demod=dict(channel_hz=4_000)),
    "chan-9k":         dict(_T, demod=dict(channel_hz=9_000)),
    "band-300-2800":   dict(_T, demod=dict(voice_band=(300, 2_800))),
    "agc-fast":        dict(_T, demod=dict(carrier_tau_s=0.1)),
}


# Transponder context: plain variants vs the same with the traffic heard before each clip, scored on the SAME clips
# (only those with traffic logged). `stt_hints` also names the nearby callsigns in the speech prompt (config flag).
_X = dict(only_with_traffic=True)
XPDR_VARIANTS = {
    "current":            dict(_T, **_X),
    "stt-hints":          dict(_T, xpdr=True, stt_hints=True, **_X),
    "fuse":               dict(fuse="gpt-5.4", **_X),
    "fuse+traffic":       dict(fuse="gpt-5.4", xpdr=True, **_X),
    "fuse+traffic+hints": dict(fuse="gpt-5.4", xpdr=True, stt_hints=True, **_X),
}


def redemod_wav(path: Path, params: dict, sr: int = 16_000) -> Path:
    """Re-demodulate the IQ saved next to a clip's WAV into a temporary WAV (caller deletes it)."""
    from .iq import demod_clip, sidecar

    cu8 = path.with_suffix(".cu8")
    return audio.write_tmp(demod_clip(cu8.read_bytes(), sidecar(cu8), sr, **params), sr)


def clip_ts(path: Path):
    """UTC time of a clip from its path (data/audio/2026-11-30/064339.wav -> 2026-11-30 06:43:39Z)."""
    from datetime import datetime, timezone

    return datetime.strptime(f"{path.parent.name} {path.stem[:6]}", "%Y-%m-%d %H%M%S").replace(tzinfo=timezone.utc)


def clip_traffic(path: Path, root: Path = ROOT) -> list[dict]:
    """Transponder traffic heard in the minutes before this clip (empty if no bursts were logged then)."""
    from . import config, transponder

    return transponder.traffic_at(clip_ts(path), config.load(), root)


def run_variant(path: Path, v: dict, api=None, root: Path = ROOT) -> str:
    api = api or client()
    if v.get("demod") is not None:
        tmp = redemod_wav(path, v["demod"])
        try:
            return run_variant(tmp, {k: x for k, x in v.items() if k != "demod"}, api, root)
        finally:
            tmp.unlink(missing_ok=True)
    if v.get("calls") is not None:                       # every call of the clip transcribed on its own (the live default)
        from . import config, transcribe as tr

        cfg = config.load()
        cfg = {**cfg, "transcribe": {**cfg["transcribe"], "split_calls": True, "split_gap_s": v["calls"]}}
        return tr.transcribe_clip(path, cfg, api)[0]
    traffic = clip_traffic(path, root) if v.get("xpdr") else None      # transponder-aware variant
    if v.get("fuse"):                                     # intermediate correction step: several hypotheses fused by an LLM
        from . import config, correct, transponder

        near = transponder.callsigns(traffic) if traffic else None
        hyps = correct.hypotheses(path, config.load(), api, callsigns=near if v.get("stt_hints") else None)
        return correct.fuse(hyps, known=near, traffic=traffic, model=v["fuse"], api=api)["text"]
    if v.get("split"):
        x, sr = audio.read_wav(path)
        parts = audio.split_on_pauses(x, sr, gap_s=v["split"])
        one = dict(v, split=None)
        out = []
        for p in parts:
            tmp = to_tmp(p, sr)
            try:
                out.append(run_variant(tmp, one, api, root))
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
        from . import transponder

        kw["prompt"] = v["prompt"] if isinstance(v["prompt"], str) else build_prompt(
            transponder.callsigns(traffic) if traffic and v.get("stt_hints") else None)
    with _wav_file(path, v["prep"]) as f:
        return api.audio.transcriptions.create(file=f, **kw).text.strip()


def _scorable(v: dict, label: dict, root: Path) -> bool:
    audio_path = root / label["audio"]
    if v.get("demod") is not None and not audio_path.with_suffix(".cu8").exists():
        return False
    return not v.get("only_with_traffic") or bool(clip_traffic(audio_path, root))


def evaluate_detail(root: Path = ROOT, variants: dict | None = None, api=None) -> dict[str, dict]:
    """Per variant: mean WER, mean callsign recall (on clips whose label has callsigns) and the number of clips scored.
    Demod variants are scored only on labelled clips with saved IQ; `only_with_traffic` variants only on clips that
    have transponder traffic logged."""
    labels = load_labels(root / "data/eval/labels.jsonl")
    out = {}
    for name, v in (variants or VARIANTS).items():
        todo = [l for l in labels.values() if _scorable(v, l, root)]
        hyps = [run_variant(root / l["audio"], v, api, root) for l in todo]
        w = [wer(l["text"], h) for l, h in zip(todo, hyps)]
        c = [r for l, h in zip(todo, hyps) if (r := callsign_recall(l["text"], h)) is not None]
        out[name] = {"wer": sum(w) / len(w) if w else float("nan"), "callsign": sum(c) / len(c) if c else float("nan"), "n": len(w)}
    return out


def evaluate(root: Path = ROOT, variants: dict | None = None, api=None) -> dict[str, float]:
    """Mean WER per variant (see evaluate_detail for callsign recall)."""
    return {k: d["wer"] for k, d in evaluate_detail(root, variants, api).items()}


def labels_with_iq(root: Path = ROOT) -> int:
    return sum((root / l["audio"]).with_suffix(".cu8").exists() for l in load_labels(root / "data/eval/labels.jsonl").values())
