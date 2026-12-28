"""Explain an answer as a container: one part's letters inside the other's, C(O)AT = COAT.

Every part is backed by a lookup, as in a charade (charade.py): accepted_answers() for the
definition, accepted_letters() for both parts, and an indicator between them that past
clues used for a container.

The indicator does not say which part is outside: past clues use "in", "about" and others
both ways, and the lexicon stores both under one name. So both ways round are tried.

Not found: a part that needs wordplay of its own, and an indicator that is split ("put A
in B") or not between the parts ("eating nothing, cat ...").
"""

from collections.abc import Collection, Iterator
from dataclasses import dataclass

from cryptic_agent.agent.charade import (
    MAX_WORDS,
    Part,
    accepted_letters,
    charade_words,
    definitions_for,
    is_link,
    letters_by_span,
)
from cryptic_agent.agent.fastpass import (
    MAX_INDICATOR_WORDS,
    DefinitionHit,
    Span,
)
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.models import normalize_answer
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
    """Each way the fodder's words, cut in two, supply these letters as (outer, inner),
    each part backed by a lookup."""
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


def _indicator(
    words: list[str], gaps: list[Span], lexicon: Lexicon, exclude_urls: Collection[str]
) -> Span | None:
    """The indicator between the parts, or None if there is none or a word that is not a
    link would be left over before, between or after them."""
    before, gap, after = gaps
    others = [w for g in (before, after) for w in words[g.start : g.end]]
    for size in range(min(gap.end - gap.start, MAX_INDICATOR_WORDS), 0, -1):
        for start in range(gap.start, gap.end - size + 1):
            left = words[gap.start : start] + words[start + size : gap.end]
            text = " ".join(words[start : start + size])
            if all(is_link(w) for w in others + left) and is_container_indicator(
                text, lexicon, exclude_urls
            ):
                return Span(start, start + size)
    return None


def find_containers(
    clue: str,
    enumeration: str,
    dictionary: Dictionary,
    lexicon: Lexicon,
    *,
    pattern: str | None = None,
    exclude_urls: Collection[str] = (),
) -> list[Container]:
    """Each answer the whole clue explains as definition + container (one parse per answer)."""
    words = charade_words(clue)
    known = letters_by_span(words, lexicon, exclude_urls)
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
                    signal = _indicator(words, gaps, lexicon, exclude_urls)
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
