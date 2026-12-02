"""Small text helpers shared by the transcript checks and the rule-based detectors (Hebrew and English)."""

from __future__ import annotations

import re

APOSTROPHES = "'’׳"  # ASCII, typographic and the Hebrew geresh: צ'רלי, צ’רלי and צ׳רלי are one word
PUNCT = re.compile(r"[\"'’׳״,.;:!?()\[\]\-]")


def drop_apostrophes(text: str) -> str:
    """The text without apostrophes of any kind (צ'רלי and צ׳רלי compare equal)."""
    return text.translate({ord(c): None for c in APOSTROPHES})


def words(text: str | None) -> list[str]:
    """Lower-case words, ignoring punctuation and the apostrophes inside Hebrew letters (צ'רלי == צרלי)."""
    return re.findall(r"\w+", drop_apostrophes((text or "").lower()))


def tokens(text: str) -> list[str]:
    """Whitespace tokens after replacing punctuation with spaces (an apostrophe splits: צ'רלי -> צ רלי)."""
    return PUNCT.sub(" ", text.replace("\n", " ")).split()


def strip_token(token: str) -> str:
    """One token without its punctuation and apostrophes, lower case."""
    return PUNCT.sub("", token.lower())


def hamming(a: str, b: str) -> int:
    """Number of differing letters of two strings of the same length."""
    return sum(x != y for x, y in zip(a, b))
