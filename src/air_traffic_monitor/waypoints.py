"""Rule-based detection of reporting-point names (CVFR points around LLHZ) in a Hebrew transcript.

Bazra (בצרה) is the entry/exit point of the Herzliya CTR and is used constantly, yet speech models rarely produce
it ("בצהריים" = "at noon" is a likely mis-hearing). Detection is a *hint* for the analysis; only unambiguous
exact spellings are used to fill a missing position_point.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass

from .airport import load_points
from .text import tokens

# extra spellings / likely mis-hearings per point (Hebrew speech model output)
ALIASES: dict[str, list[str]] = {
    "BAZRA": ["בצרה", "בצרא", "בצרה", "בזרה", "בסרה"],
    "SFAIM": ["שפיים", "שפעים"],
    "APOLN": ["אפולוניה", "אפלוניה"],
    "KNTRY": ["קאנטרי קלאב", "קאנטרי", "קאונטרי קלאב", "קאונטרי"],
    "GNYAM": ["גני עם"],
    "DEROR": ["בני דרור"],
    "VINGT": ["וינגייט", "וינגיט"],
}
LIKELY_MISHEARD = {"BAZRA": ["בצהריים", "בצהרים"]}  # real Hebrew words that pilots hardly say on this frequency
PREFIXES = "מלבהוש"  # from / to / at / the / and / that


@dataclass(frozen=True)
class Mention:
    """A reporting point named in a call: its id, English name, the words heard and whether the spelling was exact."""

    id: str
    en: str
    heard: str
    exact: bool  # an accepted spelling (not a fuzzy or mis-hearing match)


def _forms() -> list[tuple[str, str, str]]:
    """(point id, English name, Hebrew form)."""
    out = []
    for p in load_points().values():
        for f in {p["he"], *ALIASES.get(p["id"], [])}:
            out.append((p["id"], p["en"], f))
    return out


def detect(text: str, cutoff: float = 0.82) -> list[Mention]:
    """The reporting points named in a call, exact spellings and known mis-hearings first, then fuzzy matches."""
    toks = tokens(text)
    forms = _forms()
    exact = {f: (i, en) for i, en, f in forms}
    mis = {w: i for i, ws in LIKELY_MISHEARD.items() for w in ws}
    names = {p["id"]: p["en"] for p in load_points().values()}
    found: dict[str, Mention] = {}

    def add(pid: str, en: str, heard: str, ex: bool) -> None:
        if pid not in found or (ex and not found[pid].exact):
            found[pid] = Mention(pid, en, heard, ex)

    for n in (2, 1):  # two-word names first ("גני עם")
        for i in range(len(toks) - n + 1):
            chunk = " ".join(toks[i : i + n])
            for cand in {chunk, chunk[1:] if len(chunk) > 4 and chunk[0] in PREFIXES else chunk}:
                if cand in exact:
                    add(*exact[cand], chunk, True)
                elif cand in mis:
                    add(mis[cand], names[mis[cand]], chunk, False)
                elif len(cand) >= 4:
                    m = difflib.get_close_matches(
                        cand,
                        [f for _, _, f in forms if " " in f] if n == 2 else [f for _, _, f in forms if " " not in f],
                        n=1,
                        cutoff=cutoff,
                    )
                    if m:
                        add(*exact[m[0]], chunk, False)
    return list(found.values())


def hints(text: str) -> str:
    """One line for the LLM prompt, or ''."""
    return "; ".join(f"{m.id} ({m.en}, heard '{m.heard}'{'' if m.exact else ', uncertain'})" for m in detect(text))


def fallback(text: str) -> str | None:
    """position_point for a call that names exactly one point with an accepted spelling; otherwise None."""
    ex = {m.id for m in detect(text) if m.exact}
    return ex.pop() if len(ex) == 1 else None
