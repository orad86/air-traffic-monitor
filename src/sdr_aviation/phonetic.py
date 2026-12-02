"""NATO phonetic alphabet as it comes out of a Hebrew/English speech model, and rule-based callsign detection.

Callsigns at LLHZ are three phonetic letters (mostly C = Charlie; D = Delta and B = Bravo (helicopters) are common, A,
O, H rarer), often shortened to the last two
(CWK -> "Whiskey Kilo"). Detection is fuzzy because the transcripts are noisy; results are *hints* for the LLM.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from .text import hamming, strip_token

# spellings seen / expected from Hebrew speech models (Hebrew script first, then English)
ALPHABET: dict[str, list[str]] = {
    "A": ["אלפא", "אלפה", "alfa", "alpha"],
    "B": ["ברבו", "בראבו", "bravo"],
    "C": ["צרלי", "צארלי", "שרלי", "charlie", "charley"],
    "D": ["דלתא", "delta"],
    "E": ["אקו", "אכו", "echo"],
    "F": ["פוקסטרוט", "פוקסטרוד", "פוקסטראט", "foxtrot"],
    "G": ["גולף", "golf"],
    "H": ["הוטל", "הוטאל", "hotel"],
    "I": ["אינדיה", "אינדיא", "india"],
    "J": ["גולייט", "גוליה", "גוליאט", "ג'ולייט", "ג'וליה", "juliet", "juliett"],
    "K": ["קילו", "kilo"],
    "L": ["לימה", "ליימה", "lima"],
    "M": ["מייק", "מאיק", "mike"],
    "N": ["נובמבר", "november"],
    "O": ["אוסקר", "oscar"],
    "P": ["פאפא", "פפה", "papa"],
    "Q": ["קוויבק", "קבק", "quebec"],
    "R": ["רומיאו", "romeo"],
    "S": ["סיירה", "סירה", "sierra"],
    "T": ["טנגו", "tango"],
    "U": ["יוניפורם", "יוניפרם", "uniform"],
    "V": ["ויקטור", "victor"],
    "W": ["וויסקי", "ויסקי", "whiskey", "whisky"],
    "X": ["אקסריי", "אקס-ריי", "xray", "x-ray"],
    "Y": ["יאנקי", "ינקי", "yankee"],
    "Z": ["זולו", "zulu"],
}
CALLSIGN_FIRST = (
    "CDBAOH"  # first letters of local callsigns, most common first (4X-C.., 4X-D.., 4X-B.. helicopters, rarely A, O, H)
)
_FORMS = {s: letter for letter, forms in ALPHABET.items() for s in forms}


def letter_for(token: str, cutoff: float = 0.8) -> str | None:
    """The letter a word stands for ("צ'רלי" -> C), allowing small spelling differences;
    None when it is no letter word."""
    word = strip_token(token)
    if len(word) < 3:
        return None
    if word in _FORMS:
        return _FORMS[word]
    matches = difflib.get_close_matches(word, _FORMS, n=1, cutoff=cutoff)
    return _FORMS[matches[0]] if matches else None


def _garbled_charlie(token: str) -> bool:
    word = strip_token(token)
    return len(word) >= 3 and word[0] in "צש" and difflib.SequenceMatcher(None, word, "צרלי").ratio() >= 0.5


@dataclass
class Candidate:
    """A run of spelled letters in a call that may be a callsign, with where in the call it was said."""

    letters: str
    at_start: bool  # within the first 3 words of the call
    at_end: bool  # in the last 3 words and not at the start: a pilot answering


def candidates(text: str) -> list[Candidate]:
    """Callsign-like runs of phonetic words in a transcript (3 letters, or the 2-letter short form)."""
    out: list[Candidate] = []
    for match in re.finditer(r"4\s*X\s*-?\s*([A-Za-z]{2,3})", text, re.I):
        out.append(Candidate(match.group(1).upper(), match.start() < 12, len(text) - match.end() < 12))
    toks = text.replace("\n", " ").split()
    n = len(toks)
    i = 0
    while i < n:
        run, j = [], i
        while j < n and (letter := letter_for(toks[j])):
            run.append(letter)
            j += 1
        if run:
            letters = "".join(run)
            groups = (
                [letters[k : k + 3] for k in range(0, len(letters), 3)]
                if len(letters) % 3 == 0 and len(letters) > 3
                else [letters[:3]]
            )
            for g, letters in enumerate(groups):  # several callsigns back to back: one candidate each
                if len(letters) == 2 and i > 0 and _garbled_charlie(toks[i - 1]):
                    letters = "C" + letters  # callsigns mostly start with C: a mangled "Charlie" before 2 letters
                if len(letters) >= 2:  # a lone letter ("Charlie") names nobody
                    first, last = g == 0, g == len(groups) - 1
                    out.append(Candidate(letters, first and i < 3, last and n - j < 3 and i >= 3))
        i = max(j, i + 1)
    return out


def resolve(cands: list[Candidate], known: dict[str, int]) -> list[tuple[str, str]]:
    """Map candidates to known callsigns where possible. Returns (callsign, how) pairs, best first."""
    res: list[tuple[str, str]] = []
    for cand in cands:
        letters = cand.letters
        if len(letters) == 3 and letters in known:
            res.append((letters, "known"))
        elif len(letters) == 2:
            matches = [k for k in known if k.endswith(letters)]
            res.append(
                (matches[0], "short form of known")
                if len(matches) == 1
                else (letters, "short form, ambiguous" if matches else "short form")
            )
        elif len(letters) == 3:
            near = [k for k in known if hamming(k, letters) == 1]
            res.append(
                (near[0], f"close to known (heard {letters})")
                if len(near) == 1
                else (letters, "new" if letters[0] in CALLSIGN_FIRST else "new, unusual first letter")
            )
    return res


def hints(text: str, known: dict[str, int]) -> str:
    """One line for the LLM prompt, or '' when nothing was detected."""
    parts = []
    for cand, (call, how) in zip(candidates(text), resolve(candidates(text), known)):
        pos = (
            "end of call (usually the pilot answering)"
            if cand.at_end and not cand.at_start
            else "start of call"
            if cand.at_start
            else "middle of call"
        )
        parts.append(f"{call} ({how}; {pos})")
    return "; ".join(parts)


def norm_callsign(text) -> str | None:
    """'4X-CSN', 'csn' -> 'CSN' (registration prefix and punctuation dropped); None for nothing."""
    if not text:
        return None
    cleaned = re.sub(r"[^A-Z0-9]", "", str(text).upper())
    if cleaned.startswith("4X") and len(cleaned) > 2:
        cleaned = cleaned[2:]
    return cleaned or None


def validate(callsign: str | None, text: str, known: dict[str, int]) -> str | None:
    """Reject a callsign the transcript does not support (LLMs like to complete or invent letters).

    Known aircraft are always accepted. Otherwise the letters must have been heard: equal to a detected run,
    or its short form. If the model added letters that were not heard, fall back to what was heard."""
    normed = norm_callsign(callsign)
    if not normed:
        return None
    if normed in known:
        return normed
    heard = [c.letters for c in candidates(text)]
    if any(normed == h or normed.endswith(h) for h in heard):
        return normed
    return heard[0] if heard else None


def fallback(text: str, known: dict[str, int]) -> str | None:
    """Callsign for a call the LLM left blank: exactly one three-letter callsign starting with C/D/B/A/O/H (or a known
    one) was spelled out in the transcript. Anything ambiguous returns None."""
    found = {
        c.letters
        for c in candidates(text)
        if len(c.letters) == 3 and (c.letters[0] in CALLSIGN_FIRST or c.letters in known)
    }
    return found.pop() if len(found) == 1 else None


# canonical spoken forms (as in the transcription prompt), for naming callsigns to the speech model
LETTER_WORD = {
    "A": "אלפא",
    "B": "ברבו",
    "C": "צ'רלי",
    "D": "דלתא",
    "E": "אקו",
    "F": "פוקסטרוט",
    "G": "גולף",
    "H": "הוטל",
    "I": "אינדיה",
    "J": "ג'ולייט",
    "K": "קילו",
    "L": "לימה",
    "M": "מייק",
    "N": "נובמבר",
    "O": "אוסקר",
    "P": "פאפא",
    "Q": "קוויבק",
    "R": "רומיאו",
    "S": "סיירה",
    "T": "טנגו",
    "U": "יוניפורם",
    "V": "ויקטור",
    "W": "וויסקי",
    "X": "אקס-ריי",
    "Y": "יאנקי",
    "Z": "זולו",
}


def callsign_words(callsign: str) -> str:
    """'CWK' -> "צ'רלי וויסקי קילו"."""
    return " ".join(LETTER_WORD[c] for c in callsign if c in LETTER_WORD)


def closest(callsign: str, roster, max_diff: int = 1) -> str | None:
    """The roster callsign a mis-heard callsign most likely meant: fewest differing letters (3-letter codes;
    a 2-letter short form must equal the last two letters). Only a unique best match within max_diff letters counts:
    on a tie, or when nothing is close, None. One letter, not two: most callsigns start with C,
    so sharing the first letter proves nothing. The roster is the set of aircraft really around,
    so a callsign outside it is a mis-hearing."""
    scored = []
    for sighting in roster:
        if len(callsign) == 3 and len(sighting) == 3:
            scored.append((hamming(callsign, sighting), sighting))
        elif len(callsign) == 2 and len(sighting) == 3:
            scored.append((hamming(callsign, sighting[1:]) * 3, sighting))  # one wrong letter of two is too weak
    scored.sort()
    if scored and scored[0][0] <= max_diff and (len(scored) == 1 or scored[1][0] > scored[0][0]):
        return scored[0][1]
    return None


def _in_order(heard: str, callsign: str) -> bool:
    it = iter(callsign)
    return all(ch in it for ch in heard)


def spelled(text: str) -> list[str]:
    """The callsign-like letter runs in a text (at least 2 letters:
    a lone garbled "Charlie" says nothing about who it is)."""
    return [c.letters for c in candidates(text) if len(c.letters) >= 2]


def supported(callsign: str, text: str) -> bool:
    """Do the words of the transcript support this callsign? True if a spelled-out run equals it, is its short form
    (last 2-3 letters), has its letters in order (the speech model dropped one: "Charlie Alpha" for CHA), or differs
    from it in exactly one letter. Used before applying a call to a known aircraft: the transponder (or the context)
    says who is around, the words must still say who is calling."""
    for heard in spelled(text):
        if callsign == heard or callsign.endswith(heard) or (len(heard) < len(callsign) and _in_order(heard, callsign)):
            return True
        if len(heard) == 3 and len(callsign) == 3 and hamming(heard, callsign) == 1:
            return True
    return False
