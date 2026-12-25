"""Explain an answer as a charade: parts joined in clue order, CAR + PET = CARPET.

Nothing in a charade can be checked from the clue's letters alone, so the evidence
is the lexicon, held to two standards:

  accepting an answer  strict: accepted_answers() and accepted_letters() below say what
                       counts. The thesaurus alone never does.
  looking for rivals   loose: the thesaurus counts too, for parts and definitions. An
                       answer is safe only when no other charade explains the clue.

Rivals by another mechanism are not looked for here: verify() asks every answer for
a past clue linking its definition instead. "Like state analysis" (5) is the charade
AS + SAY; TASTE, an anagram of "state", has no past clue for "Like" or "analysis".

Not found: parts out of clue order ("A after B"), and parts needing a mechanism of
their own (a reversed or beheaded synonym).
"""

import re
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, replace

from cryptic_agent.agent.fastpass import (
    Candidate,
    DefinitionHit,
    Span,
    WordplayHit,
    definition_hits,
    fits,
)
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.models import (
    enumeration_lengths,
    normalize_answer,
    normalize_phrase,
    strip_accents,
)
from cryptic_agent.tools.dictionary import Dictionary
from cryptic_agent.tools.wordplay import check_answer, matches_pattern

MAX_WORDS = 6  # in a part or definition; 'well-known' counts as two
MAX_LITERAL_LETTERS = 3  # "a", "on", "the" used as they are; longer ones are rarely literal

# Words that only connect definition and wordplay. Deliberately short: a word that
# could plausibly be an indicator or part of a definition does not belong here.
LINK_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "being", "by", "for", "from",
        "gets", "getting", "gives", "giving", "has", "have", "in", "is", "it", "its",
        "makes", "making", "of", "on", "or", "provides", "s", "shows", "so", "that",
        "the", "this", "to", "was", "when", "where", "which", "while", "with",
    }
)  # fmt: skip


@dataclass(frozen=True)
class Part:
    """Clue words and the letters they supply: 'favourite' -> PET."""

    text: str
    letters: str


@dataclass(frozen=True)
class Charade:
    answer: str
    definition: DefinitionHit
    parts: tuple[Part, ...]
    link_words: tuple[str, ...]


def charade_words(clue: str) -> list[str]:
    """The words normalize_phrase() sees, but keeping case and apostrophes.

    verify() counts and orders words that way, so the search must split alike: if
    'car-favourite' were one word here, a rival built from 'favourite' would be missed.
    """
    return [w for w in re.findall(r"[A-Za-z0-9'’]+", strip_accents(clue)) if normalize_phrase(w)]


def is_link(word: str) -> bool:
    return all(piece in LINK_WORDS for piece in normalize_phrase(word).split())


def letter_parses(
    candidate: Candidate, words: list[str]
) -> Iterator[tuple[DefinitionHit, WordplayHit, list[str]]]:
    """Each way a definition and indicated letter wordplay (an anagram, a hidden word...)
    share out the whole clue, with the link words left over."""
    for definition in candidate.definitions:
        for wordplay in candidate.wordplay:
            if wordplay.indicator_span is None:
                continue
            spans = (definition.span, wordplay.span, wordplay.indicator_span)
            if any(definition.span.overlaps(s) for s in spans[1:]):
                continue
            left = [w for i, w in enumerate(words) if not any(s.start <= i < s.end for s in spans)]
            if all(is_link(w) for w in left):
                yield definition, wordplay, left


def _variants(text: str) -> set[str]:
    text = text.strip(" ,.;:!?'\"‘’“”")
    return {text, text.removesuffix("'s").removesuffix("’s")}  # 's is often "is"


def _past_answers(text: str, lexicon: Lexicon, exclude_urls: Collection[str]) -> set[str]:
    return {
        e.value
        for variant in _variants(text)
        for e in lexicon.definition_answers(variant, exclude_urls=exclude_urls)
    }


# --- what counts as evidence when ACCEPTING a charade ---
# Measured on Guardian clues with no model: with the thesaurus counting as well, 11 of
# 263 confirmed charades were wrong; with these rules 0 of 165, and 0 of 192 on older
# held-out puzzles. To relax either rule, add lexicon.synonyms() to it.


def accepted_answers(definition: str, lexicon: Lexicon, exclude_urls: Collection[str]) -> set[str]:
    """What a definition may mean: answers a past clue gave it."""
    return _past_answers(definition, lexicon, exclude_urls)


def accepted_letters(text: str, lexicon: Lexicon, exclude_urls: Collection[str]) -> set[str]:
    """What a part may supply: a past clue's answer, an abbreviation, or a short word as is."""
    letters = _past_answers(text, lexicon, exclude_urls) | {
        e.value
        for t in _variants(text)
        for e in lexicon.abbreviations(t, exclude_urls=exclude_urls)
    }
    literal = normalize_answer(text)
    if literal.lower() == normalize_phrase(text) and len(literal) <= MAX_LITERAL_LETTERS:
        letters.add(literal)
    return letters


# --- finding charades ---


def letters_by_span(
    words: list[str], lexicon: Lexicon, exclude_urls: Collection[str], *, strict: bool
) -> dict[Span, set[str]]:
    """Every string of letters each run of words can stand for."""
    found: dict[Span, set[str]] = {}
    for start in range(len(words)):
        for end in range(start + 1, min(start + MAX_WORDS, len(words)) + 1):
            text = " ".join(words[start:end])
            letters = accepted_letters(text, lexicon, exclude_urls)
            if not strict:
                for variant in _variants(text):
                    letters.update(lexicon.synonyms(variant))
            found[Span(start, end)] = letters - {""}
    return found


def _split(
    words: list[str], span: Span, letters: str, known: Mapping[Span, set[str]], whole: str
) -> tuple[tuple[Part, ...], tuple[str, ...]] | None:
    """Parts and link words that use up `span` and spell `letters`, or None.

    A part that is the `whole` answer never counts: that is a second definition.
    """
    if span.start == span.end:
        return None if letters else ((), ())
    for end in range(span.start + 1, min(span.start + MAX_WORDS, span.end) + 1):
        for piece in sorted(known[Span(span.start, end)], key=lambda p: (-len(p), p)):
            if piece != whole and letters.startswith(piece):
                rest = _split(words, Span(end, span.end), letters[len(piece) :], known, whole)
                if rest is not None:
                    part = Part(" ".join(words[span.start : end]), piece)
                    return (part, *rest[0]), rest[1]
    if is_link(words[span.start]):
        rest = _split(words, Span(span.start + 1, span.end), letters, known, whole)
        if rest is not None:
            return rest[0], (words[span.start], *rest[1])
    return None


def explain_part(
    fodder: str, produces: str, whole: str, lexicon: Lexicon, exclude_urls: Collection[str] = ()
) -> tuple[Part, ...] | None:
    """How the fodder's words supply these letters on strict evidence, or None."""
    words = charade_words(fodder)
    if not all(normalize_answer(w) for w in words):
        return None  # a number: no evidence here accounts for it
    known = letters_by_span(words, lexicon, exclude_urls, strict=True)
    found = _split(words, Span(0, len(words)), normalize_answer(produces), known, whole)
    return found[0] if found else None


def in_clue_order(words: list[str], fodders: list[list[str]]) -> bool:
    """Are these words exactly the fodders, in this order, with only link words between?"""
    if not words:
        return not fodders
    size = len(fodders[0]) if fodders else 0
    if size and words[:size] == fodders[0] and in_clue_order(words[size:], fodders[1:]):
        return True
    return is_link(words[0]) and in_clue_order(words[1:], fodders)


def definitions_for(
    words: list[str],
    enumeration: str,
    dictionary: Dictionary,
    lexicon: Lexicon,
    *,
    strict: bool,
    pattern: str | None,
    exclude_urls: Collection[str],
) -> Iterator[tuple[DefinitionHit, Span]]:
    """Each answer a definition at either end may mean, and the words left for wordplay."""
    length = sum(enumeration_lengths(enumeration))
    for hit in definition_hits(words, length, lexicon, exclude_urls, max_words=MAX_WORDS):
        answer = normalize_answer(hit.answer)
        if not fits(dictionary, answer, enumeration, pattern):
            # A rival need only be as real as verify() asks: CAR PAL (3,3), word by word.
            if strict or not check_answer(dictionary, answer, enumeration).valid:
                continue
            if pattern and not matches_pattern(answer, pattern):
                continue
        if strict and answer not in accepted_answers(hit.text, lexicon, exclude_urls):
            continue
        at_start = hit.span.start == 0
        rest = Span(hit.span.end, len(words)) if at_start else Span(0, hit.span.start)
        yield replace(hit, answer=answer), rest


def find_charades(
    clue: str,
    enumeration: str,
    dictionary: Dictionary,
    lexicon: Lexicon,
    *,
    strict: bool,
    pattern: str | None = None,
    exclude_urls: Collection[str] = (),
) -> list[Charade]:
    """Each answer the whole clue explains as definition + charade (one parse per answer).

    strict: only evidence good enough to accept an answer. Otherwise the thesaurus
    counts too, which is how to look for rivals.
    """
    words = charade_words(clue)
    known = letters_by_span(words, lexicon, exclude_urls, strict=strict)
    found: dict[str, Charade] = {}
    for hit, rest in definitions_for(
        words,
        enumeration,
        dictionary,
        lexicon,
        strict=strict,
        pattern=pattern,
        exclude_urls=exclude_urls,
    ):
        if hit.answer in found:
            continue  # the first parse is kept
        split = _split(words, rest, hit.answer, known, hit.answer)
        if split is not None:
            found[hit.answer] = Charade(hit.answer, hit, *split)
    return list(found.values())
