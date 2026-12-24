"""Does a piece of text give the answer away?

    leaks("CARPET", "It's a car-pet!")          True   (spaces and punctuation ignored)
    leaks("CARPET", "C, then A, then R, ...")   True   (spelled out)
    leaks("TEN", "often")                       False  (inside another word)

Being too strict only costs a rewording, so where a case is unclear this says True.
"""

import re

from cryptic_agent.models import normalize_answer, strip_accents


def leaks(answer: str, text: str) -> bool:
    """Whether whole neighbouring words, or spelled-out letters, join up into the answer."""
    target = normalize_answer(answer)
    plain = strip_accents(text)
    words = re.findall(r"[A-Za-z]+", plain)
    # A capital that merely starts a word ("Take Each") spells nothing; others may
    # ("s-EVERE ST-orm", "**T**ake", "C then A").
    capitals = re.findall(r"[A-Z]+", re.sub(r"\b[A-Z](?=[a-z])", "", plain))
    singles = [w for w in words if len(w) == 1]
    return bool(target) and any(_joins(target, runs) for runs in (words, capitals, singles))


def _joins(target: str, pieces: list[str]) -> bool:
    """Whether some unbroken run of pieces, joined, is exactly the target."""
    for start in range(len(pieces)):
        joined = ""
        for piece in pieces[start:]:
            joined += piece.upper()
            if joined == target:
                return True
            if not target.startswith(joined):
                break
    return False
