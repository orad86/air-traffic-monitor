"""Spoken Hebrew numbers -> digits, and the standard CVFR altitudes used on the frequency."""

from __future__ import annotations

import re

STANDARD_ALTITUDES = (800, 1200, 1600, 2000)  # feet: the CVFR levels; on this frequency these numbers are altitudes
_STRIP = re.compile(r"[\"'’׳״,.;:!?()\[\]\-]")

_DIGITS = {
    "אפס": "0",
    "אחד": "1",
    "אחת": "1",
    "שתיים": "2",
    "שניים": "2",
    "שתי": "2",
    "שלוש": "3",
    "שלושה": "3",
    "ארבע": "4",
    "ארבעה": "4",
    "חמש": "5",
    "חמישה": "5",
    "שש": "6",
    "שישה": "6",
    "שבע": "7",
    "שבעה": "7",
    "שמונה": "8",
    "תשע": "9",
    "תשעה": "9",
}
_HUNDREDS = {"מאה": 100, "מאתיים": 200, "מאתים": 200}


def numbers(toks: list[str]) -> list[str]:
    """Spoken Hebrew numbers -> digits: "אחד אפס" -> "10", "אלף מאתיים" -> "1200", "שלוש מאות" -> "300"."""
    out: list[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if t == "אלפיים":
            out.append("2000")
            i += 1
        elif t == "אלף":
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


def altitudes(text: str) -> list[int]:
    """Standard altitudes (800 / 1200 / 1600 / 2000) said in the text, as digits or Hebrew words, in order."""
    toks = _STRIP.sub(" ", text.replace("\n", " ")).split()
    found = [int(t) for t in numbers(toks) if t.isdigit() and int(t) in STANDARD_ALTITUDES]
    return found
