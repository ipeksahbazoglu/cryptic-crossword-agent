"""What the user typed, checked against what the model says they typed.

The model reads a message and picks out a clue, its length and the letters in it. These
functions make sure that each of them really is in the user's own words.
"""

import re
from collections.abc import Collection, Sequence

from cryptic_agent.agent.charade import LINK_WORDS
from cryptic_agent.models import enumeration_lengths, normalize_answer, normalize_phrase

WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
LENGTH = re.compile(  # "7", but not "5th", "letter 5" or "5 is S": those are places
    r"(?<!\d)(?<!letter )(?<!place )(?<!position )\d+"
    r"(?!\d|st\b|nd\b|rd\b|th\b|\s*(?:is|=)\s*(?-i:[A-Z])\b)",
    re.I,
)
NUMBERS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
NUMBERS += ["eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen"]
NUMBERS += ["eighteen", "nineteen"]
for tens in ("twenty", "thirty"):
    NUMBERS += [tens, *(f"{tens} {unit}" for unit in NUMBERS[:9])]
NUMBERS.append("forty")
ENUMERATED = re.compile(  # "... garden (6)" at the end of a line or of a quotation
    r"([^\n]*[^\s\n])\s*[(\[]\s*(\d+(?:\s*[,\-–]\s*\d+)*)(?:\s+letters)?\s*[)\]]"
    r"(?=[\s.!?*]*(?:$|[\"”’'»]))",
    re.M | re.I,
)

LENGTH_AT_END = re.compile(  # "(4)", "4 letters" or ", four letters"
    r"\s*(?:[(\[]\s*(\d[\d\s,\-–]*)(?:letters?)?\s*[)\]]"
    r"|[\s,;:.–-]\s*(\d+(?:\s*[,\-–]\s*\d+)*)\s*letters?"
    r"|[,;:.–-]\s*([a-z]+(?:[ -][a-z]+)?)\s+letters?)[\s.]*$",
    re.I,
)

QUOTED_AT_END = re.compile(  # an apostrophe inside a word closes nothing
    r"[\"“«]([^\"“”«»]+)[\"”»]?$|(?<!\w)['‘]((?:[^'‘’]|(?<=\w)['’](?=\w))+)['’]?$"
)
CLUE_NUMBER = re.compile(  # "12.", "12a", "3 down", or "12" before a capital: not "50 men"
    r"^\d{1,2}(?:(?:[ad]|\s*(?:ac|dn|across|down))\b[.:)]?|[.:)]|(?=\s+(?-i:[A-Z])))\s*", re.I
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


def split_length(clue: str) -> tuple[str, str]:
    """A clue and the length at its end, if any: 'Cat in jacket, 4 letters' or '... (4)'."""
    clue = " ".join(clue.split())
    end = LENGTH_AT_END.search(clue)
    if not end or (end[3] and normalize_phrase(end[3]) not in NUMBERS):
        return clue, ""
    return clue[: end.start()], as_enumeration(end[1] or end[2] or end[3])


def typed_clue(text: str, answers: Collection[str] | None) -> tuple[str, str, str, str] | None:
    """The first clue a message sets out, '... (5)' at the end of a line or quotation: what
    comes before it, the clue, its length and what comes after. Not a guess with its length,
    nor a question that ends in one. answers: words it may be about, None when no clue is open.
    '..., 5 letters' is left to the model: "I have a clue, 5 letters" looks the same."""
    for m in ENUMERATED.finditer(text):
        after = text[m.end() :].lstrip(" .!?*")
        clue = _without_lead_in(m[1].strip(), quoted=after[:1] in {*"\"”’'»"})
        asked = re.match(r"[ .!*]*\?", text[m.end() :]) and clue == m[1].strip()
        clue = CLUE_NUMBER.sub("", clue)
        length = as_enumeration(m[2])
        lengths, words = enumeration_lengths(length), normalize_phrase(clue).split()
        guess = [len(w) for w in words[-len(lengths) :]] == lengths and LINK_WORDS.issuperset(
            words[: -len(lengths)]  # "is it carpet (6)"
        )
        about = answers is not None and _is_counted(clue, sum(lengths), answers)
        if len(words) > 1 and not (asked or guess or about):
            return text[: text.index(clue, m.start())], clue, length, text[m.end() :]
    return None


def _without_lead_in(line: str, *, quoted: bool) -> str:
    """The clue in 'try this: ...' or 'what about "..."'. quoted: a quotation ends after it.
    One word left over is no clue, so then the colon or the quotes are the clue's own."""
    found = QUOTED_AT_END.search(line) if quoted or line[-1] in "\"”’'»" else None
    clue = (found[1] or found[2]) if found else re.split(r":\s+", line, maxsplit=1)[-1]
    return clue.strip() if len(normalize_phrase(clue).split()) > 1 else line


def as_enumeration(length: str) -> str:
    """A length as a clue prints it: '(7 letters)' or 'seven' -> '7', '3 4' -> '3,4'."""
    length = re.sub(r"[()]|\bletters?\b", "", length, flags=re.I).strip()
    word = normalize_phrase(length)
    if word in NUMBERS:
        return str(NUMBERS.index(word) + 1)
    return re.sub(r"\s", "", re.sub(r"(?<=\d)\s+(?=\d)", ",", length))


def says_length(enumeration: str, pattern: str, text: str) -> bool:
    """Whether the user gave this length, as numbers or through a pattern of that size."""
    lengths = enumeration_lengths(enumeration)
    if pattern:
        given, typed = read_pattern(pattern, sum(lengths), text)
        if typed and len(given) == sum(lengths):
            return True
    words = f" {normalize_phrase(text)} "
    said = {int(n) for n in LENGTH.findall(text)}
    said |= {n for n, word in enumerate(NUMBERS, 1) if f" {word} " in words}
    return set(lengths) <= said


def slots(pattern: str, dash: str = "") -> str:
    """One character per letter, '?' for a gap: 't.e_ s?n' -> 'T?E?S?N'."""
    return re.sub(r"[_.*]", "?", re.sub(r"[\s,/]", "", pattern).replace("-", dash)).upper()


def read_pattern(pattern: str, size: int, text: str) -> tuple[str, bool]:
    """The pattern's slots, and whether the user typed it. A dash may stand between words
    (T?E-S?N) or for a gap (T-E-S-N): whichever makes it the right size."""
    dash = "?" if len(slots(pattern)) != size and len(slots(pattern, "?")) == size else ""
    given = slots(pattern, dash)
    return given, bool(given) and given in slots(text, dash)


def fill(known: str, pattern: str, letters: Sequence[tuple[int, str]], text: str) -> str:
    """The known letters, one slot each, with those the user has just named put in.
    A '?' for a letter takes one out. InvalidInputError says what doesn't fit."""
    size = len(known)
    filled = list(known)
    given, pattern_typed = read_pattern(pattern, size, text)
    if given:
        if not re.fullmatch(r"[A-Z?]+", given) or len(given) != size:
            raise InvalidInputError(
                f"the known letters should fill {size} places, with ? for a gap."
            )
        filled = [new if new != "?" else old for new, old in zip(given, filled, strict=True)]
    named_now = list(given or "?" * size)
    for place, named in letters:
        letter = named.strip().upper()
        if not 1 <= abs(place) <= size:
            raise InvalidInputError(f"there is no place {place}: the answer has {size} letters.")
        if not re.fullmatch(r"[A-Z?]", letter):
            raise InvalidInputError("there should be one letter from A to Z for each place.")
        at = place - 1 if place > 0 else place
        filled[at] = named_now[at] = letter
    together = "".join(named_now)  # "begins with tr" names T and R side by side
    typed = {
        letter
        for word in WORD.findall(re.sub(r"\ba(?= [A-Z]\b)", "", text))  # "I have a T"
        if len(word) == 1 or word.isupper() or normalize_answer(word) in together
        for letter in normalize_answer(word)
    }
    new = {letter for letter, old in zip(filled, known, strict=True) if letter != old} - {"?"}
    if pattern_typed:
        typed |= set(given)
    if new - typed:
        raise InvalidInputError(
            f"the letters {', '.join(sorted(new - typed))} weren't found in what they typed. It "
            "helps to type letters as capitals, or as a pattern like T??E."
        )
    return "".join(filled)


def presented_clues(text: str, answers: Collection[str] = ()) -> list[str]:
    """What a reply sets out as a clue: words that end in an enumeration, like '... (6)'.
    Not an answer with its length, 'gives MARBLES (7)', nor a count, 'has seven letters (7)'."""
    return [
        m[1]
        for m in ENUMERATED.finditer(text)
        if not _is_counted(m[1], sum(enumeration_lengths(m[2])), answers)
    ]


def _is_counted(before: str, size: int, answers: Collection[str]) -> bool:
    if any(f" {normalize_phrase(before)}".endswith(f" {answer.lower()}") for answer in answers):
        return True
    # All the capitals at the end, so that a clue printed in capitals is still a clue.
    capitals = re.search(r"(?:\b[A-Z]+\b[\s\-]*)+[\"”’'*]*$", before)
    if capitals and len(normalize_answer(capitals[0])) == size:
        return True
    count = re.search(r"(\w+(?:[ -]\w+)?)[ -]letters?(?: \w+){0,2}$", before, re.I)
    said = normalize_phrase(count[1]).split() if count else []
    number = NUMBERS[size - 1] if 0 < size <= len(NUMBERS) else ""
    return bool(said) and (said[-1] in (str(size), number) or " ".join(said) == number)


def is_one_of(presented: str, clues: Sequence[str], typed: Sequence[str]) -> bool:
    """Whether this is one of the clues, whatever leads up to it, or a part of one, or
    something the user typed."""
    shown = f" {normalize_phrase(presented)} "
    quoted = re.split(r"[:\"“”‘«]|(?<!\w)'", presented.rstrip("\"”’'» "))[-1]
    piece = f" {normalize_phrase(quoted)} "
    return any(f" {normalize_phrase(clue)} " in shown for clue in clues) or any(
        piece.strip() and piece in f" {normalize_phrase(text)} " for text in [*clues, *typed]
    )
