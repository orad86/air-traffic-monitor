"""Intermediate step between transcription and analysis: fuse several transcriptions of one recording.

Different speech systems fail differently on noisy radio audio (one stops after the first call, another invents a
callsign). An LLM that sees all hypotheses, the aviation glossary and the callsigns active on the frequency can pick
the consistent reading. It must not invent: it may only choose between / merge hypotheses and fix words to
phonetically similar glossary terms or known callsigns.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import audio, phonetic
from . import transponder
from .transcribe import PROMPT_ALPHABET, PROMPT_POINTS, build_prompt, client, log_usage

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["text", "confidence"],
    "properties": {"text": {"type": "string"}, "confidence": {"type": "string", "enum": ["low", "medium", "high"]}},
}

SYSTEM = f"""You correct machine transcripts of very short, noisy AM radio calls between the Herzliya tower and VFR pilots \
(Hebrew with English terms). You receive several transcriptions of the SAME recording made by different speech \
systems. They disagree where the audio is unclear. One may have caught only the first call while another caught \
more.

Produce the single most likely transcript of what was actually said.
- Where hypotheses agree, keep it. Where they differ, choose the reading that fits air-traffic phraseology and the \
context, or merge pieces from different hypotheses (calls in order, one after another).
- Callsigns are three NATO phonetic words, usually starting with Charlie (צ'רלי) but also Delta (דלתא) or Bravo (ברבו, \
helicopters), more rarely Alfa/Oscar/Hotel (אלפא/אוסקר/הוטל); often shortened to the last two. \
Write them as phonetic words exactly as in the hypotheses (e.g. צ'רלי וויסקי קילו), never as letters. Prefer a known \
active callsign when a heard one is close to it. "TRANSPONDER TRAFFIC" lists aircraft that are really around (callsign, \
altitude, climbing/level/descending, ground): a callsign heard one letter off from one of them is most likely that \
aircraft. Many aircraft are not listed, so never replace a clearly heard callsign only because it is not in the list.
- Phonetic alphabet: {PROMPT_ALPHABET}. Reporting points: {PROMPT_POINTS} (בצרה is the CTR entry/exit point). Runways 10 \
and 28 ("אחד אפס", "שתיים שמונה"). Standard altitudes 800, 1200, 1600, 2000 are altitudes. In the circuit "עם הרוח" \
means downwind; "מספר 1/2" is the sequence number.
- Write numbers as digits.
- NEVER invent. Do not add words, callsigns, numbers or whole calls that no hypothesis supports. You may change a word \
only to a phonetically similar glossary term or known callsign. If a part is unintelligible, leave it out. A shorter \
honest transcript is better than a complete invented one.
- Output only the JSON object: the corrected text, and your confidence (low if the hypotheses disagree a lot)."""


def hypotheses(
    wav: Path, cfg: dict, api=None, repeats: int = 2, denoise: bool = True, callsigns: list[str] | None = None
) -> list[str]:
    """Several transcriptions: gpt-4o-transcribe (repeated: it is not deterministic), gpt-transcribe, and
    gpt-4o-transcribe on noise-reduced audio (a different input gives different errors)."""
    api = api or client()
    model = os.environ.get("TRANSCRIBE_MODEL", "gpt-4o-transcribe")
    language = cfg["transcribe"]["language"]
    keywords = [w.strip() for w in PROMPT_ALPHABET.split(",")] + [w.strip() for w in PROMPT_POINTS.split(",")]
    if callsigns:  # [transponder] stt_hints: nearby callsigns as spoken words
        keywords += [phonetic.callsign_words(c) for c in callsigns[:6]]
    context = (
        "תעבורת רדיו קצרה בין מגדל הרצליה לטייסי VFR: סימני קריאה של שלוש אותיות פונטיות, מסלול 10 או 28, הקפה, רוח."
    )

    def one(kind: str) -> str:
        path = wav
        if kind == "denoised":
            x, sr = audio.read_wav(wav)
            path = audio.write_tmp(audio.denoise(x, sr), sr)
        try:
            return _one(kind, path)
        finally:
            if kind == "denoised":
                path.unlink(missing_ok=True)

    def _one(kind: str, path: Path) -> str:
        with open(path, "rb") as f:
            if kind != "second":
                r = api.audio.transcriptions.create(model=model, file=f, language=language, prompt=build_prompt())
            else:
                r = api.audio.transcriptions.create(
                    model="gpt-transcribe", file=f, languages=[language, "en"], keywords=keywords, prompt=context
                )
        return (r.text or "").strip().replace("\n", " ")

    kinds = ["primary"] * repeats + ["second"] + (["denoised"] if denoise else [])
    with ThreadPoolExecutor(len(kinds)) as ex:
        out = list(ex.map(one, kinds))
    log_usage("hypotheses", model, audio=str(wav), n=len(out))
    seen, uniq = set(), []
    for t in out:
        if t and t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def build_user(
    hyps: list[str], known: list[str] | None = None, recent: list[str] | None = None, traffic: list[dict] | None = None
) -> str:
    parts = []
    if traffic:
        parts.append(transponder.prompt_line(traffic))
    if known:
        parts.append(
            "ACTIVE CALLSIGNS (aircraft around with a transponder when known; 3-letter codes, most likely first): "
            + ", ".join(known)
        )
    if recent:
        parts.append("RECENT CALLS (oldest first):\n" + "\n".join(f"- {t}" for t in recent[-4:]))
    parts.append("TRANSCRIPTIONS OF THE NEW RECORDING:\n" + "\n".join(f"{i + 1}. {h}" for i, h in enumerate(hyps)))
    return "\n\n".join(parts)


def fuse(
    hyps: list[str],
    known: list[str] | None = None,
    recent: list[str] | None = None,
    api=None,
    model: str | None = None,
    traffic: list[dict] | None = None,
) -> dict:
    """LLM fusion of the hypotheses. Returns {"text", "confidence"}; with 0/1 hypothesis nothing needs fusing."""
    if not hyps:
        return {"text": "", "confidence": "low"}
    if len(hyps) == 1:
        return {"text": hyps[0], "confidence": "medium"}
    api = api or client()
    model = model or os.environ.get("FUSE_MODEL", "gpt-5.4")  # the small model invents text: use the stronger one
    r = api.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_user(hyps, known, recent, traffic)},
        ],
        response_format={"type": "json_schema", "json_schema": {"name": "fused", "strict": True, "schema": SCHEMA}},
    )
    log_usage("fuse", model, tokens=getattr(getattr(r, "usage", None), "total_tokens", None))
    out = json.loads(r.choices[0].message.content)
    out["text"] = out["text"].strip()
    return out if out["text"] else {"text": hyps[0], "confidence": "low"}
