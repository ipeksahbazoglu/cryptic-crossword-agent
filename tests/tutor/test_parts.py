"""The tutor's code-only pieces: the leak check, highlighting and the practice clues."""

import pytest

from cryptic_agent.agent.verify import verify
from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.models import normalize_answer, normalize_phrase
from cryptic_agent.tools.dictionary import Dictionary
from cryptic_agent.tutor.chat import FALLBACKS
from cryptic_agent.tutor.highlight import highlights
from cryptic_agent.tutor.leaks import leaks, mentions
from cryptic_agent.tutor.practice import PracticeClue, practice_clues


@pytest.mark.parametrize(
    "text",
    [
        "It's carpet.",
        "a car-pet, perhaps",
        "CAR + PET",
        "**CAR**PET",
        "C-A-R-P-E-T",
        "C, A, R, P, E and T: c a r p e t",
        "1. C\n2. A\n3. R\n4. P\n5. E\n6. T",
        "It starts with C, then A, then R, then P, then E, then T",
        "look: s-CAR PET-al",
        "the word cárpet's origin",
        "a 'car' and then, of course, a 'pet'",
        "First C, then A. I put R next, then P, E, T.",
        "The carpets were red.",
        "a carpeted floor",
        "TEPRAC, read backwards",
        "t, e, p, r, a, c from the end",
    ],
)
def test_leak_is_caught(text: str) -> None:
    assert leaks("Carpet", text)


@pytest.mark.parametrize(
    ("answer", "text"),
    [
        ("TEN", "This often happens when you listen."),
        ("ERA", "There are several operas."),
        ("TEN", "The tenor was tense."),  # too short for other endings to mean anything
        ("HISS", "This is his."),
        ("CARPET", "Starts with C, and the second part is a favourite animal."),
        ("TEA", "The first words are Take Each Apple."),  # quoting a clue
        ("", "nothing to keep secret"),
    ],
)
def test_harmless_text_is_not_a_leak(answer: str, text: str) -> None:
    assert not leaks(answer, text)


@pytest.mark.parametrize(
    ("answer", "text"),
    [("MARBLES", "Think of a marble."), ("BOXES", "It's a box."), ("LEMON", "le-mons")],
)
def test_singular_and_plural_are_leaks(answer: str, text: str) -> None:
    assert leaks(answer, text)


@pytest.mark.parametrize(
    ("answer", "text", "clue"),
    [
        ("PEEK", "Look at 'Keep', and turn it.", "Keep turning for a quick look"),  # backwards
        ("LOVE", "'lovers' is the definition", "What lovers feel"),
        ("BUTTERCUP", "'Goat' and 'trophy' are the ones.", "Goat with trophy is a yellow flower"),
    ],
)
def test_words_of_the_clue_are_not_leaks(answer: str, text: str, clue: str) -> None:
    assert not leaks(answer, text, clue)


def test_quoted_pieces_join_up_around_clue_words() -> None:
    text = "'Goat' is a joking 'butter', and 'trophy' a 'cup'."
    assert leaks("BUTTERCUP", text, "Goat with trophy is a yellow flower")


def test_what_the_user_types_is_matched_exactly() -> None:
    assert mentions("LOVER", "maybe lover")
    assert not mentions("LOVER", "maybe lovers")


def test_no_answer_is_in_both_fallbacks() -> None:
    first, second = FALLBACKS
    words = normalize_phrase(first).split()
    runs = {"".join(words[i:j]) for i in range(len(words)) for j in range(i + 1, i + 4)}
    assert leaks("PART", first) and not leaks("PART", second)
    assert not [r for r in runs if leaks(r, first) and leaks(r, second)]


def sheet(definition: tuple[str, str], *steps: tuple[str, str | None, str]) -> Worksheet:
    return Worksheet.model_validate(
        {
            "answer": "x",
            "definitions": [{"text": definition[0], "position": definition[1]}],
            "wordplay": [
                {"mechanism": m, "indicator": i, "fodder": f, "produces": "x", "explanation": ""}
                for m, i, f in steps
            ],
            "link_words": [],
            "confidence": "confirmed",
            "alternatives": [],
        }
    )


@pytest.mark.parametrize(
    ("clue", "parse", "expected"),
    [
        (
            "Senator, arranged crime!",
            sheet(("crime", "end"), ("anagram", "arranged", "Senator")),
            {"definition": [2], "indicator": [1], "fodder": [0]},
        ),
        (  # the definition is the last 'cook', not the first
            "Cook meat for cook",
            sheet(("cook", "end"), ("anagram", "Cook", "meat")),
            {"definition": [3], "indicator": [0], "fodder": [1]},
        ),
        (  # 'in' next to the fodder, not the earlier link word
            "Bird in cage in church tower",
            sheet(("Bird", "start"), ("container", "in", "church tower")),
            {"definition": [0], "indicator": [3], "fodder": [4, 5]},
        ),
        (  # a hyphenated word is printed as one; a split indicator is two
            "Leaves of well-known plant for tea",
            sheet(("tea", "end"), ("container", "of ... for", "well-known plant")),
            {"definition": [5], "indicator": [1, 4], "fodder": [2, 3]},
        ),
        (  # an &lit clue: the definition is also the wordplay
            "Star moving",
            sheet(("Star moving", "whole"), ("anagram", "moving", "Star")),
            {"definition": [0, 1], "indicator": [1], "fodder": [0]},
        ),
        (  # letters from an earlier step are not clue words
            "Clover loses head, turning up",
            sheet(
                ("up", "end"), ("deletion", "loses head", "Clover"), ("reversal", "turning", "x")
            ),
            {"definition": [4], "indicator": [1, 2, 3], "fodder": [0]},
        ),
    ],
)
def test_highlights(clue: str, parse: Worksheet, expected: dict[str, list[int]]) -> None:
    assert highlights(clue, parse) == expected


@pytest.mark.parametrize("clue", practice_clues(), ids=lambda c: c.worksheet.answer)
def test_practice_parse_builds_its_answer(clue: PracticeClue) -> None:
    parse = clue.worksheet
    verdict = verify(parse, clue.clue, clue.enumeration, Dictionary([parse.answer]))
    checks = {c.name: c for c in verdict.checks}
    assert not verdict.failed()
    assert checks["every word has a role"].passed  # each word exactly once

    steps = {s.mechanism: s for s in parse.wordplay}
    letters = [normalize_answer(s.produces) for s in parse.wordplay]
    if "container" in steps:  # everything else goes inside the container's letters
        outer = normalize_answer(steps["container"].produces)
        inner = "".join(x for x in letters if x != outer)
        assert parse.answer in {outer[:i] + inner + outer[i:] for i in range(1, len(outer))}
        assert normalize_phrase(steps["container"].fodder) == outer.lower()
    elif "charade" in steps:
        assert "".join(letters) == parse.answer
    elif "double_definition" in steps:
        assert len(parse.definitions) == 2
    else:  # code can check these fully
        assert all(c.passed for n, c in checks.items() if n.startswith("wordplay"))
        assert "wordplay builds the answer" in checks


def test_practice_clues_cover_the_techniques() -> None:
    assert len(practice_clues()) == 8
    assert {s.mechanism for c in practice_clues() for s in c.worksheet.wordplay} >= {
        "anagram", "hidden_word", "charade", "reversal", "deletion", "container", "acrostic",
        "double_definition",
    }  # fmt: skip


def test_practice_explanations_highlight_real_clue_words() -> None:
    for clue in practice_clues():
        found = highlights(clue.clue, clue.worksheet)
        assert found["definition"]
        used = [i for spots in found.values() for i in spots]
        assert len(used) == len(set(used))
