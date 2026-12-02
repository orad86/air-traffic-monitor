"""Measure transcription quality against hand-typed labels (word error rate)."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from . import audio
from .config import ROOT
from .hebrew_numbers import numbers as _numbers
from .phonetic import letter_for
from .storage import append_jsonl, clip_id_of_audio, clip_time, read_jsonl
from .text import drop_apostrophes
from .transcribe import PROMPT_ALPHABET, PROMPT_POINTS, build_prompt, client

LABELS = ROOT / "data/eval/labels.jsonl"


def words(text: str) -> list[str]:
    """Lower-case words. Phonetic-alphabet runs become letters ("Charlie Sierra November" -> "csn");
    spoken numbers become digits."""
    text = drop_apostrophes(text.lower())  # keep צ'רלי in one piece
    toks = re.sub(r"[^\w\s]", " ", text.replace("-", " ")).split()
    out: list[tuple[str, bool]] = []  # (word, is_letter_run)
    for t in _numbers(toks):
        letter = letter_for(t) if not t.isdigit() else None
        if letter and out and out[-1][1]:
            out[-1] = (out[-1][0] + letter.lower(), True)
        elif letter:
            out.append((letter.lower(), True))
        else:
            out.append((t, False))
    return [w for w, _ in out]


_NOT_CALLSIGNS = {"qnh", "vfr", "atc", "ctr", "ifr", "tma", "atis"}


def callsign_runs(text: str) -> list[str]:
    """Callsign-like tokens in a transcript: letter runs (spelled phonetically or typed, e.g. 'csn',
    'wk') of 2-3 letters."""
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
    """Word error rate of a hypothesis against a reference transcript (normalised words)."""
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
    """Hand-typed transcripts by clip id (data/eval/labels.jsonl)."""
    return {r["id"]: r for r in read_jsonl(path)}


def save_label(entry: dict, text: str, path: Path = LABELS) -> None:
    """Append a hand-checked transcript for one clip to the labels file."""
    append_jsonl(path, {"id": entry["id"], "audio": entry["audio"], "text": text})


def _wav_file(path: Path, prep: str | None):
    """The audio to send: the file itself, or a denoised copy in memory (prep="denoise")."""
    if not prep:
        return open(path, "rb")
    if prep != "denoise":
        raise ValueError(f"unknown audio preparation: {prep}")
    x, sr = audio.read_wav(path)
    buf = audio.to_wav_bytes(audio.denoise(x, sr), sr)
    buf.name = "a.wav"
    return buf


# Context-style prompt and literal keywords for gpt-transcribe (its API differs from gpt-4o-transcribe).
GPT_TRANSCRIBE_CONTEXT = (
    "תעבורת רדיו קצרה בין מגדל הרצליה לטייסי VFR: סימני קריאה של שלוש אותיות פונטיות, מסלול 10 או 28, הקפה, רוח."
)
GPT_TRANSCRIBE_KEYWORDS = [w.strip() for w in (PROMPT_ALPHABET + ", " + PROMPT_POINTS).split(",")]


VARIANTS = {
    "current": dict(calls=0.4),  # the live path: every call of the clip on its own request (transcribe_clip)
    "calls-0.6s": dict(calls=0.6),
    "whole-clip": dict(model=None, language="he", prompt=True, prep=None),  # one request for the whole clip
    "no-prompt": dict(model=None, language="he", prompt=False, prep=None),
    "denoise": dict(model=None, language="he", prompt=True, prep="denoise"),
    "mini": dict(model="gpt-4o-mini-transcribe", language="he", prompt=True, prep=None),
    "gpt-transcribe": dict(  # the successor of gpt-4o-transcribe (issue #16)
        model="gpt-transcribe",
        languages=["he", "en"],
        prompt=GPT_TRANSCRIBE_CONTEXT,
        keywords=GPT_TRANSCRIBE_KEYWORDS,
        prep=None,
    ),
}


# Demodulator variants: re-demodulate the saved raw IQ (<clip>.cu8) and transcribe with the current settings.
# Only clips captured with save_iq have IQ; `iq-baseline` is the live demodulator, so compare against that.
_T = dict(model=None, language="he", prompt=True, prep=None)
DEMOD_VARIANTS = {
    "iq-baseline": dict(_T, demod={}),
    "afc": dict(_T, demod=dict(afc=True)),
    "afc+sync": dict(_T, demod=dict(afc=True, detector="sync")),
    "afc+sync-4k": dict(_T, demod=dict(afc=True, detector="sync", channel_hz=4_000)),
    "chan-4k": dict(_T, demod=dict(channel_hz=4_000)),
    "chan-9k": dict(_T, demod=dict(channel_hz=9_000)),
    "band-300-2800": dict(_T, demod=dict(voice_band=(300, 2_800))),
    "agc-fast": dict(_T, demod=dict(carrier_tau_s=0.1)),
}


# Transponder context: plain variants vs the same with the traffic heard before each clip, scored on the SAME clips
# (only those with traffic logged). `stt_hints` also names the nearby callsigns in the speech prompt (config flag).
_X = dict(only_with_traffic=True)
XPDR_VARIANTS = {
    "current": dict(_T, **_X),
    "stt-hints": dict(_T, xpdr=True, stt_hints=True, **_X),
}


def redemod_wav(path: Path, params: dict, sr: int = 16_000) -> Path:
    """Re-demodulate the IQ saved next to a clip's WAV into a temporary WAV (caller deletes it)."""
    from .iq import demod_clip, sidecar

    cu8 = path.with_suffix(".cu8")
    return audio.write_tmp(demod_clip(cu8.read_bytes(), sidecar(cu8), sr, **params), sr)


def clip_ts(path: Path) -> datetime:
    """UTC time of a clip from its path (data/audio/2026-11-30/064339.wav -> 2026-11-30 06:43:39Z)."""
    return clip_time(clip_id_of_audio(path))


def clip_traffic(path: Path, root: Path = ROOT) -> list[dict]:
    """Transponder traffic heard in the minutes before this clip (empty if no bursts were logged then)."""
    from . import config, transponder

    return transponder.traffic_at(clip_ts(path), config.load(), root)


def run_variant(path: Path, variant: dict, api=None, root: Path = ROOT) -> str:
    """Transcribe one clip with an eval variant (model, prompt, demodulation, call splitting) and return the text."""
    api = api or client()
    if variant.get("demod") is not None:
        tmp = redemod_wav(path, variant["demod"])
        try:
            return run_variant(tmp, {k: x for k, x in variant.items() if k != "demod"}, api, root)
        finally:
            tmp.unlink(missing_ok=True)
    if variant.get("calls") is not None:  # every call of the clip transcribed on its own (the live default)
        from . import config
        from . import transcribe as tr

        cfg = config.load()
        cfg = {**cfg, "transcribe": {**cfg["transcribe"], "split_calls": True, "split_gap_s": variant["calls"]}}
        return tr.transcribe_clip(path, cfg, api)[0]
    traffic = clip_traffic(path, root) if variant.get("xpdr") else None  # transponder-aware variant
    kw = {"model": variant["model"] or config.model("transcribe")}
    if variant.get("language"):
        kw["language"] = variant["language"]
    if variant.get("languages"):  # gpt-transcribe: list of expected languages instead of `language`
        kw["languages"] = variant["languages"]
    if variant.get("keywords"):  # gpt-transcribe: literal terms that may appear
        kw["keywords"] = variant["keywords"]
    if variant.get("prompt"):
        from . import transponder

        kw["prompt"] = (
            variant["prompt"]
            if isinstance(variant["prompt"], str)
            else build_prompt(transponder.callsigns(traffic) if traffic and variant.get("stt_hints") else None)
        )
    with _wav_file(path, variant["prep"]) as f:
        return api.audio.transcriptions.create(file=f, **kw).text.strip()


def _scorable(variant: dict, label: dict, root: Path) -> bool:
    audio_path = root / label["audio"]
    if variant.get("demod") is not None and not audio_path.with_suffix(".cu8").exists():
        return False
    return not variant.get("only_with_traffic") or bool(clip_traffic(audio_path, root))


def evaluate_detail(root: Path = ROOT, variants: dict | None = None, api=None) -> dict[str, dict]:
    """Per variant: mean WER, mean callsign recall (on clips whose label has callsigns) and the number of clips scored.
    Demod variants are scored only on labelled clips with saved IQ; `only_with_traffic` variants only on clips that
    have transponder traffic logged."""
    labels = load_labels(root / "data/eval/labels.jsonl")
    out = {}
    for name, v in (variants or VARIANTS).items():
        todo = [label for label in labels.values() if _scorable(v, label, root)]
        hyps = [run_variant(root / label["audio"], v, api, root) for label in todo]
        w = [wer(label["text"], h) for label, h in zip(todo, hyps)]
        c = [r for label, h in zip(todo, hyps) if (r := callsign_recall(label["text"], h)) is not None]
        out[name] = {
            "wer": sum(w) / len(w) if w else float("nan"),
            "callsign": sum(c) / len(c) if c else float("nan"),
            "n": len(w),
        }
    return out


def labels_with_iq(root: Path = ROOT) -> int:
    """How many labelled clips still have their raw IQ (needed by the demodulation variants)."""
    return sum(
        (root / label["audio"]).with_suffix(".cu8").exists()
        for label in load_labels(root / "data/eval/labels.jsonl").values()
    )
