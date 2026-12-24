"""Does a piece of text give the answer away?

    leaks("CARPET", "It's a car-pet!")               True   (spaces and punctuation ignored)
    leaks("CARPET", "C, then A, then R, ...")        True   (spelled out)
    leaks("CARPET", "a 'car' and then a 'pet'")      True   (quoted pieces)
    leaks("CARPET", "carpets, carpeted, TEPRAC")     True   (other forms, backwards)
    leaks("TEN", "often")                            False  (inside another word)

Being too strict only costs a rewording, so where a case is unclear `leaks` says True.
`mentions` is for what the user typed: exactly the answer, however it is split up.
"""

import re

from cryptic_agent.models import normalize_answer, normalize_phrase, strip_accents

QUOTED = re.compile(r"(?<![A-Za-z])[\"'‘“]([A-Za-z]+)[,.]?[\"'’”](?![A-Za-z])")
MIN_STEM = 3  # don't take the S off HIS
MIN_LONG = 4  # CARPET- and TEPRAC are clear giveaways; TEN- and ARE (from ERA) are not


def mentions(answer: str, text: str) -> bool:
    """Whether neighbouring words, or spelled-out letters, join up into the answer."""
    target = normalize_answer(answer)
    return bool(target) and any(_joins({target}, run) for run in _runs(text))


def leaks(answer: str, text: str, clue: str = "") -> bool:
    """Whether the text gives the answer, another form of it, or the pieces of it. Words
    of the clue are on show already, so they count only as part of the answer itself."""
    target = normalize_answer(answer)
    if not target:
        return False
    in_clue = {w.upper() for w in normalize_phrase(clue).split()}
    forms = {target} | (_forms(target) - in_clue)
    words, capitals, singles = _runs(text)
    quoted = [w for w in QUOTED.findall(strip_accents(text)) if w.upper() not in in_clue]
    if any(_joins(forms, run) for run in (words, capitals, singles, quoted)):
        return True
    if len(target) >= MIN_LONG and any(
        w.upper().startswith(target) and w.upper() not in in_clue for w in words
    ):
        return True
    # "First M, then A. I put R next": an A or I between may be just a word.
    spelled = "".join(singles).upper()
    orders = {target, target[::-1]} if len(target) >= MIN_LONG else {target}
    return len(target) > 1 and any(re.search("[AI]*".join(order), spelled) for order in orders)


def _forms(target: str) -> set[str]:
    """Plural, singular and backwards."""
    stems = {target.removesuffix("S"), target.removesuffix("ES")}
    if target.endswith("SS"):
        stems = set()
    backwards = {target[::-1]} if len(target) >= MIN_LONG else set()
    return {target + "S", target + "ES"} | backwards | {s for s in stems if len(s) >= MIN_STEM}


def _runs(text: str) -> tuple[list[str], list[str], list[str]]:
    """The words, the runs of capitals and the single letters of a text, in order."""
    plain = strip_accents(text)
    words = re.findall(r"[A-Za-z]+", plain)
    # A capital that merely starts a word ("Take Each") spells nothing; others may
    # ("s-EVERE ST-orm", "**T**ake", "C then A").
    capitals = re.findall(r"[A-Z]+", re.sub(r"\b[A-Z](?=[a-z])", "", plain))
    return words, capitals, [w for w in words if len(w) == 1]


def _joins(targets: set[str], pieces: list[str]) -> bool:
    """Whether some unbroken run of pieces, joined, is exactly one of the targets."""
    longest = max(map(len, targets))
    for start in range(len(pieces)):
        joined = ""
        for piece in pieces[start:]:
            joined += piece.upper()
            if joined in targets:
                return True
            if len(joined) >= longest:
                break
    return False
