"""A container puts one part inside another, C(O)AT: what is enough to confirm one?

The invented lexicon's past clues give jacket -> COAT, pet -> CAT and, five letters or
more, nothing; "nothing" -> O is a trusted abbreviation. Its thesaurus adds links no past
clue has, which may only make rivals: garment -> COAT, moggy -> CAT.
"""

from collections.abc import Collection
from typing import Any, cast

import pytest

from cryptic_agent.agent import assemble
from cryptic_agent.agent.assemble import solve_by_code
from cryptic_agent.agent.charade import find_charades
from cryptic_agent.agent.container import explain_container, find_containers, letter_rivals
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
            "Moggy eating nothing in jacket",
            sheet("Moggy nothing"),
            id="thesaurus-only part",
        ),
        pytest.param(
            "Cat eating nothing in garment",
            sheet(definition="garment"),
            id="thesaurus-only definition",
        ),
        pytest.param(
            "Cat eating nothing today in jacket",
            sheet(links=("today", "in")),
            id="leftover word that is not a link word",
        ),
        pytest.param(
            "Cat nothing eating jacket", sheet(links=()), id="indicator not between the parts"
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
def test_unproven_containers_stay_pencilled(clue: str, ws: Worksheet) -> None:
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
    assert find_containers(CLUE, "4", words, lexicon, strict=False) == []


def test_which_part_is_inside_comes_from_the_letters() -> None:
    [(outer, inner)] = explain_container("Nothing pet", "COAT", lore())

    assert (outer.text, outer.letters) == ("pet", "CAT")
    assert (inner.text, inner.letters) == ("Nothing", "O")


def test_a_check_code_cannot_make_is_not_a_failure() -> None:
    verdict = checked(sheet("Moggy nothing"), "Moggy eating nothing in jacket")

    assert verdict.failed() == []


@pytest.mark.parametrize(
    "rival",
    [
        # Each known only to the thesaurus: too weak to accept, enough to block.
        pytest.param(
            {"nothing": ["L"], "cat": ["COT"], "jacket": ["COLT"]},
            id="container",
        ),
        pytest.param(
            {"cat eating": ["BO"], "nothing": ["AT"], "jacket": ["BOAT"]},
            id="charade",
        ),
    ],
)
def test_a_rival_blocks_the_answer(rival: dict[str, list[str]]) -> None:
    lexicon = lore(thesaurus=rival)

    assert by_verify(sheet(), lexicon=lexicon) == "pencilled"
    assert by_tier_0(lexicon=lexicon) is None


def test_a_rival_may_use_any_words_as_its_indicator() -> None:
    # CO(L)T from "in" and "nothing", signalled by "cat": unknown, and not between them.
    clue = "Cat in nothing for jacket"
    ws = sheet("Cat nothing", "in", links=("for",))
    rival = {"in": ["COT"], "nothing": ["L"], "jacket": ["COLT"]}

    assert by_verify(ws, clue) == "confirmed"
    assert by_verify(ws, clue, lore(thesaurus=rival)) == "pencilled"


def test_a_long_word_as_it_is_only_makes_a_rival() -> None:
    lexicon = lore(
        past={"companion": ["FRIEND"]}, short={"right": ["R"]}, signals={"hugging": ["container"]}
    )
    clue, words = "Fiend hugging right companion", Dictionary(["friend"])

    loose = find_containers(clue, "6", words, lexicon, strict=False)
    assert [c.answer for c in loose] == ["FRIEND"]
    assert find_containers(clue, "6", words, lexicon, strict=True) == []


def test_crossing_letters_rule_out_a_rival() -> None:
    lexicon = lore(thesaurus={"nothing": ["L"], "cat": ["COT"], "jacket": ["COLT"]})

    assert by_verify(sheet(), lexicon=lexicon, pattern="??A?") == "confirmed"
    assert by_tier_0(lexicon=lexicon, pattern="??A?") == "COAT"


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
    assert by_verify(sheet(), lexicon=lexicon) == "pencilled"


@pytest.mark.parametrize(
    ("clue", "steps"),
    [
        pytest.param(
            "Cat eating nothing at first in jacket",
            [step("Cat nothing", "eating"), step("at", "first", "A", mechanism="acrostic")],
            id="beside another step",
        ),
        pytest.param(
            "Tac stirring eating nothing in jacket",
            [step("Tac", "stirring", "CAT", mechanism="anagram"), step("CAT", "eating")],
            id="on an earlier step's letters",
        ),
    ],
)
def test_a_container_with_other_steps_is_not_checked(
    clue: str, steps: list[dict[str, Any]]
) -> None:
    verdict = checked(sheet(wordplay=steps), clue)

    assert verdict.status == "pencilled"
    assert {c.name: c.passed for c in verdict.checks}["container is certain"] is None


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
def test_the_strict_search_finds_only_what_verify_would_accept(clue: str) -> None:
    assert find_containers(clue, "4", WORDS, lore(), strict=True) == []


def test_an_excluded_puzzle_supplies_neither_part() -> None:
    # "o" and "cat" are used as they are, so each case rests on one mined part.
    for fodder in ("pet o", "cat nothing"):
        assert explain_container(fodder, "COAT", lore())
        assert explain_container(fodder, "COAT", lore(), (PUZZLE,)) == []


SCRAP = "Scrap around in cut"
SCRAP_WORDS = Dictionary(["joint", "scarp", "scrap"])


def scrap(clue: str = SCRAP, **extra: dict[str, list[str]]) -> str:
    """JO(IN)T, when "scrap" and "around" also make the anagram SCARP."""
    known: dict[str, dict[str, list[str]]] = {
        "past": {"scrap": ["JOT"], "cut": ["JOINT", "SCARP"]},
        "signals": {"around": ["container", "anagram"]},
    }
    ws = sheet("Scrap in", "around", "cut", links=(), answer="JOINT")
    ws = ws.model_copy(
        update={"wordplay": [ws.wordplay[0].model_copy(update={"produces": "JOINT"})]}
    )
    return verify(ws, clue, "5", SCRAP_WORDS, lexicon=lore(**known | extra)).status


def test_a_blocked_container_does_not_leave_its_rival_the_only_answer() -> None:
    # The charade COL + T is supported too: verify() blocks COAT, so COLT must not win.
    lexicon = lore(
        past={"jacket": ["COAT", "COLT"], "cat eating": ["COL"]}, short={"nothing": ["O", "T"]}
    )

    assert [c.answer for c in find_charades(CLUE, "4", WORDS, lexicon, strict=True)] == ["COLT"]
    assert by_verify(sheet(), lexicon=lexicon) == "pencilled"
    assert by_tier_0(lexicon=lexicon) is None


@pytest.mark.parametrize("clue", [SCRAP, "Scrap\u2014around in cut"])
def test_a_rival_made_of_the_clues_own_letters_blocks_a_container(clue: str) -> None:
    lexicon = lore(
        past={"scrap": ["JOT"], "cut": ["JOINT", "SCARP"]},
        signals={"around": ["container", "anagram"]},
    )
    found = fast_pass(clue, "5", SCRAP_WORDS, lexicon)

    assert scrap(clue) == "pencilled"
    assert solve_by_code(found, SCRAP_WORDS, lexicon) is None


def test_a_letter_rival_needs_a_definition_an_indicator_and_only_links() -> None:
    assert scrap(past={"scrap": ["JOT"], "cut": ["JOINT"]}) == "confirmed"
    thesaurus = {"cut": ["SCARP"]}
    past = {"scrap": ["JOT"], "cut": ["JOINT"]}
    assert scrap(past=past, thesaurus=thesaurus) == "confirmed"  # as for any letter wordplay
    assert scrap(signals={"around": ["container"]}) == "confirmed"


def test_a_rivals_indicator_may_be_split() -> None:
    # BO(A)T from "eating" and "cat", signalled by "Keeping ... inside".
    clue = "Keeping cat eating nothing inside jacket"
    lexicon = lore(
        thesaurus={"cat": ["A"], "eating nothing": ["BOT"], "jacket": ["BOAT"]},
    )

    found = find_containers(clue, "4", WORDS, lexicon, strict=False)
    assert {c.answer for c in found} == {"BOAT", "COAT"}


LONG = "one two three four five six seven"  # past the caps of the rival search


def test_a_part_or_definition_the_rival_search_cannot_see_is_unchecked() -> None:
    lexicon = lore(past={"jacket": ["COAT"], LONG: ["CAT", "COAT"]})
    part = checked(sheet(f"{LONG} nothing"), f"{LONG} eating nothing in jacket", lexicon)
    meaning = checked(sheet(definition=LONG), f"Cat eating nothing in {LONG}", lexicon)

    assert (part.status, meaning.status) == ("pencilled", "pencilled")
    assert part.failed() == meaning.failed() == []


def test_a_container_has_exactly_one_definition() -> None:
    # "For" is a link word, so no other rule objects to calling it a definition.
    ends = [{"text": "jacket", "position": "end"}, {"text": "For", "position": "start"}]
    lexicon = lore(past={"jacket": ["COAT"], "for": ["COAT"]})

    assert by_verify(sheet(definitions=ends), f"For {CLUE}", lexicon) == "pencilled"


def test_crossing_letters_reach_the_strict_search() -> None:
    lexicon = lore(past={"jacket": ["COAT", "COLT"]}, short={"nothing": ["O"]})

    assert find_containers(CLUE, "4", WORDS, lexicon, strict=True, pattern="??L?") == []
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


def test_a_letter_rival_leaves_only_link_words() -> None:
    lexicon = lore(past={"cut": ["SCARP"]}, signals={"around": ["anagram"]})

    def rivals(clue: str) -> set[str]:
        return letter_rivals(clue, "5", SCRAP_WORDS, lexicon, pattern=None, exclude_urls=())

    assert rivals("Scrap around for cut") == {"SCARP"}
    assert rivals("Scrap around today cut") == set()


def test_a_rival_still_needs_some_word_as_its_indicator() -> None:
    assert find_containers("Cat nothing jacket", "4", WORDS, lore(), strict=False) == []


def test_no_lexicon_no_container() -> None:
    assert verify(sheet(), CLUE, "4", WORDS).status == "pencilled"
