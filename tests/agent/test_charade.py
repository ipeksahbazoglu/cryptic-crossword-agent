"""Charades rest on the lexicon, not on letters: what is enough to confirm one?

The miniature lexicon backs CAR + PET = CARPET with past clues (vehicle, motor -> CAR;
favourite, dear -> PET; floor covering -> CARPET), all from one puzzle. Its thesaurus
adds links no past clue has: automobile -> CAR, rug -> CARPET, and a rival, CARPAL.
"""

from typing import Any

import pytest

from cryptic_agent.agent.assemble import solve_by_code
from cryptic_agent.agent.charade import accepted_letters
from cryptic_agent.agent.fastpass import fast_pass
from cryptic_agent.agent.verify import Status, verify
from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.tools.dictionary import Dictionary

CLUE = "Vehicle favourite floor covering"
CARPET = Dictionary(["carpet"])
WITH_RIVAL = Dictionary(["carpet", "carpal"])
CARPET_PUZZLE = "https://times.example/2/"


def step(fodder: str, produces: str, mechanism: str = "charade") -> dict[str, Any]:
    return {
        "mechanism": mechanism,
        "indicator": None,
        "fodder": fodder,
        "produces": produces,
        "explanation": "",
    }


def sheet(*steps: dict[str, Any], definition: str = "floor covering", **more: Any) -> Worksheet:
    fields: dict[str, Any] = {
        "answer": "CARPET",
        "definitions": [{"text": definition, "position": "end"}],
        "wordplay": steps,
        "link_words": [],
        "confidence": "confirmed",
        "alternatives": [],
    }
    return Worksheet.model_validate(fields | more)


CAR_PET = (step("Vehicle", "CAR"), step("favourite", "PET"))


def by_verify(
    ws: Worksheet,
    clue: str,
    lexicon: Lexicon | None,
    dictionary: Dictionary = CARPET,
    exclude_urls: tuple[str, ...] = (),
) -> Status:
    return verify(ws, clue, "6", dictionary, lexicon=lexicon, exclude_urls=exclude_urls).status


def by_tier_0(
    clue: str,
    lexicon: Lexicon,
    dictionary: Dictionary = CARPET,
    exclude_urls: tuple[str, ...] = (),
) -> str | None:
    found = fast_pass(clue, "6", dictionary, lexicon, exclude_urls=exclude_urls)
    solved = solve_by_code(found, dictionary, lexicon, exclude_urls=exclude_urls)
    return solved[1].answer if solved else None


def test_a_supported_charade_is_confirmed(lexicon: Lexicon) -> None:
    assert by_verify(sheet(*CAR_PET), CLUE, lexicon) == "confirmed"
    assert by_tier_0(CLUE, lexicon) == "CARPET"


def test_link_words_may_join_the_parts(lexicon: Lexicon) -> None:
    clue = "Vehicle with favourite for floor covering"

    assert by_verify(sheet(*CAR_PET, link_words=["with", "for"]), clue, lexicon) == "confirmed"
    assert by_tier_0(clue, lexicon) == "CARPET"


def test_one_step_may_hold_both_parts(lexicon: Lexicon) -> None:
    ws = sheet(step("Vehicle favourite", "CARPET"))

    assert by_verify(ws, CLUE, lexicon) == "confirmed"


def test_a_thesaurus_parse_does_not_hide_a_supported_one(lexicon: Lexicon) -> None:
    # CARP + ET, from the thesaurus, is the first parse of these words that fits.
    clue = "Motor dear floor covering"

    assert by_verify(sheet(step("Motor", "CAR"), step("dear", "PET")), clue, lexicon) == "confirmed"
    assert by_tier_0(clue, lexicon) == "CARPET"


@pytest.mark.parametrize(
    ("clue", "ws"),
    [
        pytest.param(
            "Automobile favourite floor covering",
            sheet(step("Automobile", "CAR"), step("favourite", "PET")),
            id="thesaurus-only part",
        ),
        pytest.param(
            "Vehicle favourite rug",
            sheet(*CAR_PET, definition="rug"),
            id="thesaurus-only definition",
        ),
        pytest.param(
            "Favourite vehicle floor covering",
            sheet(*CAR_PET),
            id="parts out of clue order",
        ),
        pytest.param(
            "Vehicle today favourite floor covering",
            sheet(*CAR_PET, link_words=["today"]),
            id="leftover word that is not a link word",
        ),
        pytest.param(
            "Floor covering for floor covering",
            sheet(step("Floor covering", "CARPET"), link_words=["for"]),
            id="single part",
        ),
    ],
)
def test_unproven_charades_stay_pencilled(lexicon: Lexicon, clue: str, ws: Worksheet) -> None:
    assert by_verify(ws, clue, lexicon) == "pencilled"
    assert by_tier_0(clue, lexicon) is None


def test_a_rival_known_only_to_the_thesaurus_blocks_the_answer(lexicon: Lexicon) -> None:
    # "favourite" -> PAL and "floor covering" -> CARPAL are both thesaurus-only.
    assert by_verify(sheet(*CAR_PET), CLUE, lexicon, WITH_RIVAL) == "pencilled"
    assert by_tier_0(CLUE, lexicon, WITH_RIVAL) is None


def test_no_lexicon_no_charade() -> None:
    assert by_verify(sheet(*CAR_PET), CLUE, None) == "pencilled"


def test_an_excluded_puzzle_is_no_evidence(lexicon: Lexicon) -> None:
    hidden = (CARPET_PUZZLE,)

    assert by_verify(sheet(*CAR_PET), CLUE, lexicon, exclude_urls=hidden) == "pencilled"
    assert by_tier_0(CLUE, lexicon, exclude_urls=hidden) is None


@pytest.mark.parametrize(
    "ws",
    [
        # "today" has a role on paper, but nothing supports that role.
        sheet(*CAR_PET, step("today", "", "double_definition")),
        sheet(
            *CAR_PET,
            definitions=[
                {"text": "today", "position": "start"},
                {"text": "floor covering", "position": "end"},
            ],
        ),
        # A whole-clue definition may reuse words, so it must not hide one either.
        sheet(
            *CAR_PET,
            definitions=[{"text": "Today vehicle favourite floor covering", "position": "whole"}],
        ),
    ],
)
def test_a_worksheet_cannot_hide_a_leftover_word(lexicon: Lexicon, ws: Worksheet) -> None:
    assert by_verify(ws, "Today vehicle favourite floor covering", lexicon) == "pencilled"


def test_an_anagram_is_not_a_supported_part(lexicon: Lexicon) -> None:
    ws = sheet(step("arc", "CAR", "anagram"), step("favourite", "PET"))

    assert by_verify(ws, "Arc favourite floor covering", lexicon) == "pencilled"


def test_what_a_part_may_supply(lexicon: Lexicon) -> None:
    assert "AB" in accepted_letters("sailor", lexicon, ())  # three past clues
    assert "SALT" not in accepted_letters("sailor", lexicon, ())  # only one
    assert "THE" in accepted_letters("the", lexicon, ())
    assert accepted_letters("today", lexicon, ()) == set()  # too long to use as it is
