"""Tier 0: solve a clue with code alone, when its letters or strict evidence explain it.

If the fast pass found a STRONG candidate (a definition at one end, wordplay from
separate words), code can often write the whole worksheet itself. That costs no
tokens, so it is tried first, under rules that keep it from being over-confident:

  - the wordplay must have a recognised indicator next to it (a charade has none:
    every part needs strict evidence instead, see charade.py; a container and a
    takeaway need both, see container.py and takeaway.py),
  - every remaining clue word must be a genuine link word ("a", "for", "in", ...),
  - the worksheet must pass the same verify() as any model-written one,
  - and exactly one answer may survive: if two different answers can both be
    assembled and verified, code does not guess; the clue goes to the model. A
    container or takeaway counts as an answer even when verify() refuses it for having
    a rival: otherwise the rival would be left looking like the only answer.
"""

from collections.abc import Collection

from cryptic_agent.agent.charade import Charade, charade_words, find_charades, letter_parses
from cryptic_agent.agent.container import Container, find_containers
from cryptic_agent.agent.fastpass import Candidate, FastPass, clue_words
from cryptic_agent.agent.takeaway import Takeaway, find_takeaways
from cryptic_agent.agent.verify import Verdict, verify
from cryptic_agent.agent.worksheet import Worksheet, WorksheetDefinition, WorksheetStep
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.tools.dictionary import Dictionary

EXPLANATIONS = {
    "anagram": "anagram of {fodder}",
    "hidden_word": "hidden in {fodder}",
    "reversal": "{fodder} reversed",
    "acrostic": "first or last letters of {fodder}",
    "alternation": "alternate letters of {fodder}",
}


def _worksheets(candidate: Candidate, words: list[str]) -> list[Worksheet]:
    """Every complete worksheet code can write for this candidate."""
    return [
        Worksheet(
            answer=candidate.answer,
            definitions=[
                WorksheetDefinition(
                    text=" ".join(words[definition.span.start : definition.span.end]),
                    position="start" if definition.span.start == 0 else "end",
                )
            ],
            wordplay=[
                WorksheetStep(
                    mechanism=wordplay.mechanism,  # type: ignore[arg-type]
                    indicator=wordplay.indicator,
                    fodder=wordplay.fodder,
                    produces=candidate.answer,
                    explanation=EXPLANATIONS[wordplay.mechanism].format(
                        fodder=repr(wordplay.fodder)
                    )
                    + f", indicated by {wordplay.indicator!r}",
                )
            ],
            link_words=leftover,
            confidence="confirmed",
            alternatives=[],
        )
        for definition, wordplay, leftover in letter_parses(candidate, words)
    ]


def _parts_worksheet(found: Charade | Container | Takeaway, words: list[str]) -> Worksheet:
    span = found.definition.span
    if isinstance(found, Container):
        steps = [
            WorksheetStep(
                mechanism="container",
                indicator=found.indicator,
                fodder=found.fodder,
                produces=found.answer,
                explanation=f"{found.inner.letters} ({found.inner.text!r}) inside "
                f"{found.outer.letters} ({found.outer.text!r}), indicated by {found.indicator!r}",
            )
        ]
    elif isinstance(found, Takeaway):
        # The remainder's letters are left out: they all but give the answer to a tutor's user.
        steps = [
            WorksheetStep(
                mechanism="deletion",
                indicator=found.indicator,
                fodder=f"{found.removed.text} {found.remainder.text}",
                produces=found.answer,
                explanation=f"the answer without {found.removed.letters} "
                f"({found.removed.text!r}) means {found.remainder.text!r}, "
                f"indicated by {found.indicator!r}",
            )
        ]
    else:
        steps = [
            WorksheetStep(
                mechanism="charade",
                indicator=None,
                fodder=part.text,
                produces=part.letters,
                explanation=f"{part.text!r} gives {part.letters}",
            )
            for part in found.parts
        ]
    return Worksheet(
        answer=found.answer,
        definitions=[
            WorksheetDefinition(
                text=" ".join(words[span.start : span.end]),
                position="start" if span.start == 0 else "end",
            )
        ],
        wordplay=steps,
        link_words=list(found.link_words),
        confidence="confirmed",
        alternatives=[],
    )


def solve_by_code(
    found: FastPass,
    dictionary: Dictionary,
    lexicon: Lexicon,
    *,
    pattern: str | None = None,
    exclude_urls: Collection[str] = (),
) -> tuple[Worksheet, Verdict] | None:
    """A confirmed worksheet if code alone explains the clue unambiguously, else None."""
    words = clue_words(found.clue)
    confirmed: dict[str, tuple[Worksheet, Verdict]] = {}
    sheets = [sheet for candidate in found.strong for sheet in _worksheets(candidate, words)]
    for find in (find_charades, find_containers):
        explained = find(
            found.clue,
            found.enumeration,
            dictionary,
            lexicon,
            strict=True,
            pattern=pattern,
            exclude_urls=exclude_urls,
        )
        sheets += [_parts_worksheet(e, charade_words(found.clue)) for e in explained]
    takeaways = find_takeaways(
        found.clue,
        found.enumeration,
        dictionary,
        lexicon,
        pattern=pattern,
        exclude_urls=exclude_urls,
    )
    if len({t.answer for t in takeaways}) > 1:
        return None  # each is a rival of the others: "birds missing second is bird" has many
    sheets += [_parts_worksheet(t, charade_words(found.clue)) for t in takeaways]
    for sheet in sheets:
        verdict = verify(
            sheet,
            found.clue,
            found.enumeration,
            dictionary,
            pattern=pattern,
            lexicon=lexicon,
            exclude_urls=exclude_urls,
        )
        if verdict.status == "confirmed":
            confirmed.setdefault(verdict.answer, (sheet, verdict))
    blocking = {s.answer for s in sheets if s.wordplay[0].mechanism in ("container", "deletion")}
    if len(confirmed) == 1 and blocking <= confirmed.keys():
        return next(iter(confirmed.values()))
    return None  # nothing assembled, or ambiguous: let the model decide
