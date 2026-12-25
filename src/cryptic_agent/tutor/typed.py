"""What the user typed, checked against what the model says they typed.

The model reads a message and picks out a clue, its length and the letters in it. These
functions make sure that each of them really is in the user's own words.
"""

import re
from collections.abc import Sequence

from cryptic_agent.models import enumeration_lengths, normalize_answer, normalize_phrase

WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
LENGTH = re.compile(r"\d+(?!\d|st\b|nd\b|rd\b|th\b)", re.I)  # "7" but not "5th"
NUMBERS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
NUMBERS += ["eleven", "twelve", "thirteen", "fourteen", "fifteen"]
ENUMERATED = re.compile(  # "... garden (6)" at the end of a line or of a quotation
    r"([^\n]*[^\s\n])\s*[(\[]\s*\d+(?:\s*[,\-–]\s*\d+)*(?:\s+letters)?\s*[)\]]"
    r"(?=[\s.!?*]*(?:$|[\"”’'»]))",
    re.M | re.I,
)


class InvalidInputError(ValueError):
    """The user asked for something that can't be done; the message is for them."""


def outside(clue: str, text: str) -> str | None:
    """The text without the clue, or None when the clue's words aren't in it in a row."""
    target = normalize_phrase(clue).split()
    words = [(w, m.span()) for m in WORD.finditer(text) for w in normalize_phrase(m[0]).split()]
    for i in range(len(words) - len(target) + 1):
        run = words[i : i + len(target)]
        if target and [w for w, _ in run] == target:
            return text[: run[0][1][0]] + " " + text[run[-1][1][1] :]
    return None


def says_length(enumeration: str, pattern: str, text: str) -> bool:
    """Whether the user gave this length, as numbers or through a pattern of that size."""
    lengths = enumeration_lengths(enumeration)
    if pattern and slots(pattern) in slots(text) and len(slots(pattern)) == sum(lengths):
        return True
    words = normalize_phrase(text).split()
    said = {int(n) for n in LENGTH.findall(text)}
    said |= {n for n, word in enumerate(NUMBERS, 1) if word in words}
    return set(lengths) <= said


def slots(pattern: str) -> str:
    """One character per letter, '?' for a gap: 't.e_ s?n' -> 'T?E?S?N'."""
    return re.sub(r"[_.*]", "?", re.sub(r"[\s,\-/]", "", pattern)).upper()


def fill(known: str, pattern: str, letters: Sequence[tuple[int, str]], text: str) -> str:
    """The known letters, one slot each, with those the user has just named put in.
    A '?' for a letter takes one out. InvalidInputError says what doesn't fit."""
    size = len(known)
    filled = list(known)
    given = slots(pattern)
    if given:
        if not re.fullmatch(r"[A-Z?]+", given) or len(given) != size:
            raise InvalidInputError(
                f"the known letters should fill {size} places, with ? for a gap."
            )
        filled = [new if new != "?" else old for new, old in zip(given, filled, strict=True)]
    for place, named in letters:
        letter = named.strip().upper()
        if not 1 <= abs(place) <= size:
            raise InvalidInputError(f"there is no place {place}: the answer has {size} letters.")
        if not re.fullmatch(r"[A-Z?]", letter):
            raise InvalidInputError("there should be one letter from A to Z for each place.")
        filled[place - 1 if place > 0 else place] = letter
    typed = {
        letter
        for word in WORD.findall(text)
        if len(word) == 1 or word.isupper()
        for letter in normalize_answer(word)
    }
    new = {letter for letter, old in zip(filled, known, strict=True) if letter != old} - {"?"}
    if given and given in slots(text):
        typed |= set(given)
    if new - typed:
        raise InvalidInputError(
            f"the letters {', '.join(sorted(new - typed))} weren't found in what they typed. It "
            "helps to type letters as capitals, or as a pattern like T??E."
        )
    return "".join(filled)


def presented_clues(text: str) -> list[str]:
    """What a reply sets out as a clue: words that end in an enumeration, like '... (6)'."""
    return [m[1] for m in ENUMERATED.finditer(text)]


def is_one_of(presented: str, clues: Sequence[str], typed: Sequence[str]) -> bool:
    """Whether this is one of the clues, whatever leads up to it, or a part of one, or
    something the user typed."""
    shown = f" {normalize_phrase(presented)} "
    quoted = re.split(r"[:\"“”‘«]|(?<!\w)'", presented.rstrip("\"”’'» "))[-1]
    piece = f" {normalize_phrase(quoted)} "
    return any(f" {normalize_phrase(clue)} " in shown for clue in clues) or any(
        piece.strip() and piece in f" {normalize_phrase(text)} " for text in [*clues, *typed]
    )
