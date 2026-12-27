"""Explain a clue that takes letters off its own answer and describes what is left.

"Haze losing carbon is noisy" (5) is CLOUD: without its C (carbon) it is LOUD (noisy). The
wordplay doesn't build the answer, it states a second fact about it: answer - removed =
remainder. (The usual deletion runs the other way, from a longer word down to the answer.
Here it only makes rivals.)

The evidence is the lexicon, held to the same two standards as a charade (charade.py):

  accepting an answer  strict: the clue reads definition, indicator, removed, remainder, in
                       that order. accepted_answers() for the definition and the remainder,
                       accepted_letters() for the removed letters, and an indicator that
                       past clues used for a deletion more than for anything else, and that
                       names what goes ("losing carbon", not "short" or "mostly").
  looking for rivals   loose: the thesaurus counts too, a part may be any clue word as it
                       is, the parts may come in any order, any unbroken run of words may
                       be the indicator, and the usual kind of deletion counts as well.

Which end is the definition is settled by the enumeration: both readings are looked for,
and the one whose answer has the wrong length can't be built.
"""

from collections.abc import Collection, Iterator
from dataclasses import dataclass, replace
from itertools import product

from cryptic_agent.agent.charade import (
    Part,
    accepted_answers,
    charade_words,
    definitions_for,
    is_link,
    letters_by_span,
)
from cryptic_agent.agent.fastpass import MAX_INDICATOR_WORDS, DefinitionHit, Span
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.models import enumeration_lengths, normalize_answer, normalize_phrase
from cryptic_agent.tools.dictionary import Dictionary
from cryptic_agent.tools.wordplay import check_answer, matches_pattern

# Past clues. With 3, words like "going" (seen 5 times) made charades look like deletions:
# the right answer, but the wrong explanation.
MIN_INDICATOR_SUPPORT = 10
# The words after these don't name what goes. Most take off an end or the middle: in "short
# answer" the ANS is an abbreviation, not letters the answer is short of. "Ignored", "leaves"
# and "leaving" follow the letters that go: "carbon leaves haze".
UNNAMED = frozenset(
    {
        "after the first", "almost", "briefly", "cut", "endless", "endlessly", "heartless",
        "ignored", "leaves", "leaving",
        "mostly", "nearly", "short", "topless",
    }
)  # fmt: skip

# "... can still be productive": between the removed letters and the remainder, and only
# there, these say no more than "is". Not LINK_WORDS: elsewhere they may be wordplay.
REMAINDER_LINKS = frozenset({"can", "still"})


@dataclass(frozen=True)
class Takeaway:
    answer: str
    definition: DefinitionHit
    removed: Part
    remainder: Part
    indicator: str
    link_words: tuple[str, ...]


def is_remainder_link(word: str) -> bool:
    return is_link(word) or normalize_phrase(word) in REMAINDER_LINKS


def _is_deletion_indicator(text: str, lexicon: Lexicon, exclude_urls: Collection[str]) -> bool:
    """Mostly a deletion, and of letters the clue names: "from" and "without" have each been
    one, but rarely are."""
    if normalize_phrase(text) in UNNAMED:
        return False
    types = lexicon.indicator_types(text, exclude_urls=exclude_urls)
    support = max((e.support for e in types if e.value == "deletion"), default=0)
    return support >= MIN_INDICATOR_SUPPORT and support == max(e.support for e in types)


def _cuts(letters: str) -> Iterator[tuple[str, str]]:
    """Every (removed, remainder) that takes one unbroken run out of these letters."""
    for start in range(len(letters)):
        for end in range(start + 1, len(letters) + 1):
            if end - start < len(letters):
                yield letters[start:end], letters[:start] + letters[end:]


def find_takeaways(
    clue: str,
    enumeration: str,
    dictionary: Dictionary,
    lexicon: Lexicon,
    *,
    pattern: str | None = None,
    exclude_urls: Collection[str] = (),
) -> list[Takeaway]:
    """Every reading of the whole clue as definition, indicator, removed, remainder, on
    evidence good enough to accept its answer."""
    words = charade_words(clue)
    texts = [normalize_phrase(w) for w in words]
    signals = [
        Span(start, end)
        for start in range(1, len(words))
        for end in range(start + 1, min(start + MAX_INDICATOR_WORDS, len(words)) + 1)
        if _is_deletion_indicator(" ".join(texts[start:end]), lexicon, exclude_urls)
    ]
    if not signals:
        return []
    known = letters_by_span(words, lexicon, exclude_urls, strict=True)

    def said(span: Span) -> str:
        return " ".join(words[span.start : span.end])

    found: list[Takeaway] = []
    for hit, rest in definitions_for(
        words,
        enumeration,
        dictionary,
        lexicon,
        strict=True,
        pattern=pattern,
        exclude_urls=exclude_urls,
    ):
        if hit.span.start != 0:
            continue
        cuts = set(_cuts(hit.answer))
        for signal in signals:
            for gone, left in ((g, r) for g in known for r in known if signal.end <= g.start):
                if gone.end > left.start or signal.start < rest.start:
                    continue
                links = [*words[rest.start : signal.start], *words[signal.end : gone.start]]
                links += words[left.end :]
                between = words[gone.end : left.start]
                if not all(map(is_link, links)) or not all(map(is_remainder_link, between)):
                    continue
                means = accepted_answers(said(left), lexicon, exclude_urls)
                found += [
                    Takeaway(
                        hit.answer,
                        replace(hit, text=said(hit.span)),  # with any 's, as printed
                        Part(said(gone), removed),
                        Part(said(left), remainder),
                        said(signal),
                        (*links, *between),
                    )
                    for removed, remainder in sorted(cuts)
                    if removed in known[gone] and remainder in means
                ]
    return found


def takeaway_rivals(
    clue: str,
    enumeration: str,
    dictionary: Dictionary,
    lexicon: Lexicon,
    *,
    pattern: str | None = None,
    exclude_urls: Collection[str] = (),
) -> set[str]:
    """Every answer the clue might explain by a deletion, whichever way it runs, on loose
    evidence. Where the clue does read as a takeaway, any word made by putting the removed
    letters back anywhere in what the remainder's words mean counts too, whatever it means
    itself: nothing in "City losing left is centre" says where the L goes in BASE, so BASEL
    and BASLE both fit, and the lexicon may know only one of them as a city.

    shortcut: those remainders come from past clues only. With the thesaurus too, "productive"
    gives ABLE and "power" SAY, so any clue with common words has a rival (SAYABLE)."""
    words = charade_words(clue)
    known = letters_by_span(words, lexicon, exclude_urls, strict=False)
    for i, word in enumerate(words):
        known[Span(i, i + 1)].add(normalize_answer(word))
    spans: dict[str, list[Span]] = {}
    for span, pieces in known.items():
        for piece in pieces:
            spans.setdefault(piece, []).append(span)
    length = sum(enumeration_lengths(enumeration))
    # The usual deletion: the answer is what is left of a longer word.
    longer: dict[str, set[tuple[str, ...]]] = {}
    for whole in (p for p in spans if len(p) > length):
        for removed, remainder in _cuts(whole):
            if len(remainder) == length and removed in spans:
                longer.setdefault(remainder, set()).add((removed, whole))
        for remainder in (whole[1:], whole[:-1]):  # "endless ...": no word for the letter
            longer.setdefault(remainder, set()).add((whole,))

    letters_of = {" ".join(words[s.start : s.end]): letters for s, letters in known.items()}
    readings = {  # many answers can share one: "birds missing second is bird"
        (t.removed.text, t.remainder.text)
        for t in find_takeaways(
            clue, enumeration, dictionary, lexicon, pattern=pattern, exclude_urls=exclude_urls
        )
    }
    put_back = {
        left[:at] + removed + left[at:]
        for gone, stays in readings
        for left in accepted_answers(stays, lexicon, exclude_urls)
        for removed in letters_of[gone]
        if len(removed) + len(left) == length
        for at in range(len(left) + 1)
    }

    def one_indicator(rest: Span, parts: tuple[Span, ...]) -> bool:
        """Do the words the parts leave hold an indicator, and otherwise only links?"""
        gaps, at = [], rest.start
        for part in sorted(parts, key=lambda s: s.start):
            if part.start < at:
                return False
            gaps.append(words[at : part.start])
            at = part.end
        if at > rest.end:
            return False
        gaps.append(words[at : rest.end])
        return any(gaps) and sum(not all(map(is_remainder_link, g)) for g in gaps) <= 1

    return {
        word
        for word in put_back
        if check_answer(dictionary, word, enumeration).valid
        and (not pattern or matches_pattern(word, pattern))
    } | {
        hit.answer
        for hit, rest in definitions_for(
            words,
            enumeration,
            dictionary,
            lexicon,
            strict=False,
            pattern=pattern,
            exclude_urls=exclude_urls,
        )
        if any(
            one_indicator(rest, parts)
            for letters in {
                *_cuts(hit.answer),
                *longer.get(hit.answer, ()),
                (hit.answer[1:],),
                (hit.answer[:-1],),
            }
            for parts in product(*(spans.get(piece, ()) for piece in letters))
        )
    }
