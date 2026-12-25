"""Explain an answer as a container: one part's letters inside the other's, C(O)AT = COAT.

The evidence is the lexicon, held to the same two standards as a charade (charade.py):

  accepting an answer  strict: accepted_answers() for the definition, accepted_letters()
                       for both parts, and an indicator between them that past clues used
                       for a container.
  looking for rivals   loose: the thesaurus counts too, a part may be any clue word as it
                       is, and any unbroken run of words, before, between or after the
                       parts, may be the indicator. Another answer the clue explains by
                       its own letters (an anagram, a hidden word...) is a rival as
                       well, on the test tier 0 uses: letter_rivals().

A rival with a split indicator ("keeping A inside B") is not looked for. Measured on 13,218
scraped clues, that blocked 2 or 3 right answers of 82 and no wrong one.

Neither search reads a part or definition of more than MAX_WORDS words, so a worksheet
with a longer one is not checked: a rival like it could not be seen.

The indicator does not say which part is outside: past clues use "in", "about" and others
both ways, and the lexicon stores both under one name. So both ways round are tried, for
an answer and for its rivals.

Not accepted: a part that needs wordplay of its own, and an indicator that is split ("put A
in B") or not between the parts ("eating nothing, cat ...").
"""

from collections.abc import Collection, Iterator
from dataclasses import dataclass

from cryptic_agent.agent.charade import (
    MAX_WORDS,
    Part,
    accepted_answers,
    accepted_letters,
    charade_words,
    definitions_for,
    in_clue_order,
    is_link,
    letter_parses,
    letters_by_span,
)
from cryptic_agent.agent.fastpass import (
    MAX_INDICATOR_WORDS,
    DefinitionHit,
    Span,
    clue_words,
    fast_pass,
)
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.models import normalize_answer, normalize_phrase
from cryptic_agent.tools.dictionary import Dictionary


@dataclass(frozen=True)
class Container:
    answer: str
    definition: DefinitionHit
    outer: Part
    inner: Part
    fodder: str  # both parts' words, in clue order
    indicator: str
    link_words: tuple[str, ...]


def _nestings(letters: str) -> Iterator[tuple[str, str]]:
    """Every (outer, inner) that spells these letters: inner strictly inside outer."""
    for start in range(1, len(letters) - 1):
        for end in range(start + 1, len(letters)):
            yield letters[:start] + letters[end:], letters[start:end]


def is_container_indicator(text: str, lexicon: Lexicon, exclude_urls: Collection[str]) -> bool:
    types = lexicon.indicator_types(text, exclude_urls=exclude_urls)
    return any(e.value == "container" for e in types)


def explain_container(
    fodder: str, produces: str, lexicon: Lexicon, exclude_urls: Collection[str] = ()
) -> list[tuple[Part, Part]]:
    """Each way the fodder's words, cut in two, supply these letters as (outer, inner) on
    strict evidence."""
    words = charade_words(fodder)
    nestings = set(_nestings(normalize_answer(produces)))
    found: list[tuple[Part, Part]] = []
    for cut in range(1, len(words)):
        if max(cut, len(words) - cut) > MAX_WORDS:
            continue
        first, second = " ".join(words[:cut]), " ".join(words[cut:])
        for outer, inner in ((first, second), (second, first)):
            makes_outer = accepted_letters(outer, lexicon, exclude_urls)
            makes_inner = accepted_letters(inner, lexicon, exclude_urls)
            found += [
                (Part(outer, o), Part(inner, i))
                for o, i in sorted(nestings)
                if o in makes_outer and i in makes_inner
            ]
    return found


def fills_clue(rest: list[str], parts: tuple[Part, Part], indicator: str) -> bool:
    """Are these words one part, the indicator, then the other, with only link words left?"""
    a, b = (normalize_phrase(p.text).split() for p in parts)
    signal = normalize_phrase(indicator).split()
    return in_clue_order(rest, [a, signal, b]) or in_clue_order(rest, [b, signal, a])


def _indicator(
    words: list[str],
    gaps: list[Span],
    lexicon: Lexicon,
    exclude_urls: Collection[str],
    *,
    strict: bool,
) -> Span | None:
    """The indicator among the words the parts leave (before, between and after them),
    or None if there is none or a word that is not a link would be left over."""
    for gap in gaps[1:2] if strict else gaps:
        others = [w for g in gaps if g != gap for w in words[g.start : g.end]]
        for size in range(gap.end - gap.start, 0, -1):
            for start in range(gap.start, gap.end - size + 1):
                left = words[gap.start : start] + words[start + size : gap.end]
                if not all(is_link(w) for w in others + left):
                    continue
                text = " ".join(words[start : start + size])
                if not strict or (
                    size <= MAX_INDICATOR_WORDS
                    and is_container_indicator(text, lexicon, exclude_urls)
                ):
                    return Span(start, start + size)
    return None


def letter_rivals(
    clue: str,
    enumeration: str,
    dictionary: Dictionary,
    lexicon: Lexicon,
    *,
    pattern: str | None,
    exclude_urls: Collection[str],
) -> set[str]:
    """Answers a past clue's definition and indicated letter wordplay explain, with only
    link words left over: what tier 0 could confirm."""
    # As printed, and split at dashes too, which is how the parts of a container are read.
    return {
        candidate.answer
        for text in {clue, " ".join(charade_words(clue))}
        for candidate in fast_pass(
            text, enumeration, dictionary, lexicon, pattern=pattern, exclude_urls=exclude_urls
        ).strong
        for definition, _, _ in letter_parses(candidate, clue_words(text))
        if candidate.answer in accepted_answers(definition.text, lexicon, exclude_urls)
    }


def find_containers(
    clue: str,
    enumeration: str,
    dictionary: Dictionary,
    lexicon: Lexicon,
    *,
    strict: bool,
    pattern: str | None = None,
    exclude_urls: Collection[str] = (),
) -> list[Container]:
    """Each answer the whole clue explains as definition + container (one parse per answer).

    strict: only evidence good enough to accept an answer. Otherwise everything that could
    make a rival counts.
    """
    words = charade_words(clue)
    known = letters_by_span(words, lexicon, exclude_urls, strict=strict)
    if not strict:
        for i, word in enumerate(words):
            known[Span(i, i + 1)].add(normalize_answer(word))
    spans: dict[str, list[Span]] = {}
    for span, pieces in known.items():
        for piece in pieces:
            spans.setdefault(piece, []).append(span)

    found: dict[str, Container] = {}
    for hit, rest in definitions_for(
        words,
        enumeration,
        dictionary,
        lexicon,
        strict=strict,
        pattern=pattern,
        exclude_urls=exclude_urls,
    ):
        for outer, inner in _nestings(hit.answer) if hit.answer not in found else ():
            for a in spans.get(outer, ()):
                for b in spans.get(inner, ()):
                    first, last = sorted((a, b), key=lambda s: s.start)
                    if first.start < rest.start or last.end > rest.end or a.overlaps(b):
                        continue
                    gaps = [
                        Span(rest.start, first.start),
                        Span(first.end, last.start),
                        Span(last.end, rest.end),
                    ]
                    signal = _indicator(words, gaps, lexicon, exclude_urls, strict=strict)
                    if signal is None:
                        continue
                    text = {s: " ".join(words[s.start : s.end]) for s in (a, b, signal)}
                    found.setdefault(
                        hit.answer,
                        Container(
                            hit.answer,
                            hit,
                            Part(text[a], outer),
                            Part(text[b], inner),
                            f"{text[first]} {text[last]}",
                            text[signal],
                            tuple(
                                words[i]
                                for g in gaps
                                for i in range(g.start, g.end)
                                if not signal.start <= i < signal.end
                            ),
                        ),
                    )
    return list(found.values())
