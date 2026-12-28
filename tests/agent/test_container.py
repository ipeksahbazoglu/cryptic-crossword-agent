"""A container puts one part inside another, C(O)AT: what is enough to confirm one?

The invented lexicon's past clues give jacket -> COAT, pet -> CAT and, five letters or
more, nothing; "nothing" -> O is a trusted abbreviation. Its thesaurus adds links no past
clue has: garment -> COAT, moggy -> CAT.
"""

from collections.abc import Collection
from typing import Any, cast

import pytest

from cryptic_agent.agent import assemble
from cryptic_agent.agent.assemble import solve_by_code
from cryptic_agent.agent.container import explain_container, find_containers
from cryptic_agent.agent.fastpass import fast_pass
from cryptic_agent.agent.verify import Verdict, verify
from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.lexicon.store import Evidence, Lexicon
from cryptic_agent.models import normalize_phrase
from cryptic_agent.tools.dictionary import Dictionary

PUZZLE = "https://times.example/4/"  # the only source of every past clue below
WORDS = Dictionary(["coat", "colt", "boat", "chat"])
CLUE = "Cat eating nothing in jacket"


class Lore:
    """Stands in for the lexicon; `hidden` puzzles give nothing."""

    def __init__(self, **extra: dict[str, list[str]]) -> None:
        self.past = {"jacket": ["COAT"], "pet": ["CAT"]} | extra.get("past", {})
        self.short = {"nothing": ["O"]} | extra.get("short", {})
        self.signals = {
            "eating": ["container"],
            "in": ["container"],
            "stirring": ["anagram"],
        } | extra.get("signals", {})
        self.thesaurus = {"garment": ["COAT"], "moggy": ["CAT"]} | extra.get("thesaurus", {})

    def _look_up(
        self, table: dict[str, list[str]], phrase: str, exclude_urls: Collection[str]
    ) -> list[Evidence]:
        found = [] if PUZZLE in exclude_urls else table.get(normalize_phrase(phrase), [])
        return [Evidence(value, 3) for value in found]

    def definition_answers(
        self, phrase: str, *, length: int | None = None, exclude_urls: Collection[str] = ()
    ) -> list[Evidence]:
        found = self._look_up(self.past, phrase, exclude_urls)
        return [e for e in found if length in (None, len(e.value))]

    def abbreviations(self, phrase: str, *, exclude_urls: Collection[str] = ()) -> list[Evidence]:
        return self._look_up(self.short, phrase, exclude_urls)

    def indicator_types(self, phrase: str, *, exclude_urls: Collection[str] = ()) -> list[Evidence]:
        return self._look_up(self.signals, phrase, exclude_urls)

    def synonyms(self, phrase: str, *, length: int | None = None) -> list[str]:
        found = self.thesaurus.get(normalize_phrase(phrase), [])
        return [term for term in found if length in (None, len(term))]


def lore(**extra: dict[str, list[str]]) -> Lexicon:
    return cast(Lexicon, Lore(**extra))


def sheet(
    fodder: str = "Cat nothing",
    indicator: str | None = "eating",
    definition: str = "jacket",
    links: tuple[str, ...] = ("in",),
    **more: Any,
) -> Worksheet:
    fields: dict[str, Any] = {
        "answer": "COAT",
        "definitions": [{"text": definition, "position": "end"}],
        "wordplay": [step(fodder, indicator)],
        "link_words": links,
        "confidence": "confirmed",
        "alternatives": [],
    }
    return Worksheet.model_validate(fields | more)


def step(fodder: str, indicator: str | None, produces: str = "COAT", **more: Any) -> dict[str, Any]:
    fields = {"mechanism": "container", "indicator": indicator, "fodder": fodder}
    return fields | {"produces": produces, "explanation": ""} | more


def by_verify(ws: Worksheet, clue: str = CLUE, lexicon: Lexicon | None = None, **kw: Any) -> str:
    return checked(ws, clue, lexicon, **kw).status


def checked(ws: Worksheet, clue: str, lexicon: Lexicon | None = None, **kw: Any) -> Verdict:
    return verify(ws, clue, "4", WORDS, lexicon=lexicon or lore(), **kw)


def by_tier_0(clue: str = CLUE, lexicon: Lexicon | None = None, **kw: Any) -> str | None:
    lexicon = lexicon or lore()
    found = fast_pass(clue, "4", WORDS, lexicon, **kw)
    solved = solve_by_code(found, WORDS, lexicon, **kw)
    return solved[1].answer if solved else None


@pytest.mark.parametrize(
    ("clue", "ws"),
    [
        pytest.param(CLUE, sheet(), id="A around B: a literal and an abbreviation"),
        pytest.param(CLUE, sheet("nothing cat"), id="parts named in the other order"),
        pytest.param(
            "Nothing in pet for jacket",
            sheet("Nothing pet", "in", links=("for",)),
            id="A in B: an abbreviation and a past clue",
        ),
        pytest.param(
            "Jacket for pet eating nothing",
            sheet(
                "pet nothing",
                definitions=[{"text": "Jacket", "position": "start"}],
                links=("for",),
            ),
            id="definition first",
        ),
        pytest.param("Cat—eating nothing in jacket", sheet(), id="words joined by a dash"),
        pytest.param(
            "Moggy eating nothing in jacket", sheet("Moggy nothing"), id="a part from the thesaurus"
        ),
        pytest.param(
            "Cat eating nothing in garment",
            sheet(definition="garment"),
            id="a definition from the thesaurus",
        ),
    ],
)
def test_a_supported_container_is_confirmed(clue: str, ws: Worksheet) -> None:
    assert by_verify(ws, clue) == "confirmed"
    assert by_tier_0(clue) == "COAT"


@pytest.mark.parametrize(
    ("clue", "ws"),
    [
        pytest.param(
            "Cat nothing for jacket",
            sheet(indicator=None, links=("for",)),
            id="no indicator",
        ),
        pytest.param(
            "Cat stirring nothing in jacket",
            sheet(indicator="stirring"),
            id="indicator of something else",
        ),
        pytest.param(
            "Cat eating nothing today in jacket",
            sheet(links=("today", "in")),
            id="leftover word that is not a link word",
        ),
        pytest.param(
            "Cat eating nothing in cat jacket",
            sheet("Cat nothing cat"),
            id="a part used twice",
        ),
        pytest.param(
            "Jacket eating in jacket",
            sheet("Jacket"),
            id="only one part",
        ),
    ],
)
def test_containers_a_tool_does_not_back_stay_pencilled(clue: str, ws: Worksheet) -> None:
    assert by_verify(ws, clue) == "pencilled"
    assert by_tier_0(clue) is None


def test_the_same_word_cannot_serve_twice() -> None:
    # One "nothing": as a part and as a link, or inside and outside.
    assert by_verify(sheet(links=("in", "nothing"))) == "pencilled"
    assert by_verify(sheet("Cat nothing nothing")) == "pencilled"
    assert by_verify(sheet(definition="nothing in jacket", links=())) == "pencilled"


@pytest.mark.parametrize("letters", ["OCAT", "CATO"])
def test_the_inner_part_must_be_strictly_inside(letters: str) -> None:
    assert explain_container("cat nothing", letters, lore()) == []
    words = Dictionary([letters])
    lexicon = lore(past={"jacket": [letters]})
    assert find_containers(CLUE, "4", words, lexicon) == []


def test_which_part_is_inside_comes_from_the_letters() -> None:
    [(outer, inner)] = explain_container("Nothing pet", "COAT", lore())

    assert (outer.text, outer.letters) == ("pet", "CAT")
    assert (inner.text, inner.letters) == ("Nothing", "O")


def test_a_check_code_cannot_make_is_not_a_failure() -> None:
    verdict = checked(sheet("Tabby nothing"), "Tabby eating nothing in jacket")

    assert verdict.failed() == []


def test_an_excluded_puzzle_is_no_evidence() -> None:
    assert by_verify(sheet(), exclude_urls=(PUZZLE,)) == "pencilled"
    assert by_tier_0(exclude_urls=(PUZZLE,)) is None


@pytest.mark.parametrize("hides", ["past", "short", "signals"])
def test_each_lookup_respects_excluded_puzzles(hides: str) -> None:
    lexicon = Lore()
    others = {t: getattr(lexicon, t) for t in ("past", "short", "signals") if t != hides}
    normal = lexicon._look_up

    def only_this_table_is_mined(
        table: dict[str, list[str]], phrase: str, exclude_urls: Collection[str]
    ) -> list[Evidence]:
        kept = any(table is t for t in others.values())
        return normal(table, phrase, () if kept else exclude_urls)

    lexicon._look_up = only_this_table_is_mined  # type: ignore[method-assign]
    backed = cast(Lexicon, lexicon)

    assert by_verify(sheet(), lexicon=backed) == "confirmed"
    assert by_verify(sheet(), lexicon=backed, exclude_urls=(PUZZLE,)) == "pencilled"
    assert by_tier_0(lexicon=backed, exclude_urls=(PUZZLE,)) is None


def test_two_supported_answers_go_past_tier_0() -> None:
    lexicon = lore(past={"jacket": ["COAT", "COLT"], "cat": ["COT"]}, short={"nothing": ["O", "L"]})

    assert by_tier_0(lexicon=lexicon) is None
    assert by_verify(sheet(), lexicon=lexicon) == "confirmed"


def test_a_container_of_an_earlier_steps_letters_is_unchecked() -> None:
    reverse = step("tac o", "back", "OCAT", mechanism="reversal")
    steps = [reverse | {"produces": "OCAT"}, step("OCAT", "eating")]

    verdict = checked(sheet(wordplay=steps), "Tac o back eating in jacket")

    assert [c.passed for c in verdict.checks if "container of" in c.name] == [None]


@pytest.mark.parametrize(
    "clue",
    [
        pytest.param("Cat stirring nothing in jacket", id="indicator of something else"),
        pytest.param("Cat nothing eating jacket", id="indicator not between the parts"),
        pytest.param("Cat eating nothing today in jacket", id="leftover word"),
    ],
)
def test_the_search_finds_only_what_verify_would_accept(clue: str) -> None:
    assert find_containers(clue, "4", WORDS, lore()) == []


def test_an_excluded_puzzle_supplies_neither_part() -> None:
    # "o" and "cat" are used as they are, so each case rests on one mined part.
    for fodder in ("pet o", "cat nothing"):
        assert explain_container(fodder, "COAT", lore())
        assert explain_container(fodder, "COAT", lore(), (PUZZLE,)) == []


def test_a_container_may_sit_beside_other_steps() -> None:
    lexicon = lore(past={"garments": ["COATS"]}, short={"small": ["S"], "nothing": ["O"]})
    small = step("small", None, "S", mechanism="charade")
    ws = sheet(
        definition="garments",
        links=("with",),
        answer="COATS",
        wordplay=[step("Cat nothing", "eating"), small],
    )
    clue = "Cat eating nothing with small garments"

    assert verify(ws, clue, "5", Dictionary(["coats"]), lexicon=lexicon).status == "confirmed"


def test_a_container_and_an_anagram_are_two_answers_for_the_model() -> None:
    # "Scrap around in cut" is JO(IN)T and also an anagram, SCARP: code doesn't choose.
    words = Dictionary(["joint", "scarp", "scrap"])
    lexicon = lore(
        past={"scrap": ["JOT"], "cut": ["JOINT", "SCARP"]},
        signals={"around": ["container", "anagram"]},
    )
    found = fast_pass("Scrap around in cut", "5", words, lexicon)

    assert solve_by_code(found, words, lexicon) is None


def test_crossing_letters_reach_the_search() -> None:
    lexicon = lore(past={"jacket": ["COAT", "COLT"]}, short={"nothing": ["O"]})

    assert find_containers(CLUE, "4", WORDS, lexicon, pattern="??L?") == []
    assert by_tier_0(lexicon=lexicon, pattern="??L?") is None


def test_tier_0_passes_crossing_letters_to_both_searches(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, str | None] = {}
    for name in ("find_charades", "find_containers"):
        monkeypatch.setattr(
            assemble,
            name,
            lambda *a, name=name, pattern=None, **k: seen.update({name: pattern}) or [],
        )

    by_tier_0(pattern="C???")

    assert seen == {"find_charades": "C???", "find_containers": "C???"}


def test_the_search_needs_an_indicator() -> None:
    assert find_containers("Cat nothing jacket", "4", WORDS, lore()) == []


def test_no_lexicon_no_container() -> None:
    assert verify(sheet(), CLUE, "4", WORDS).status == "pencilled"
