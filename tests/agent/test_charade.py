"""Charades rest on the lexicon, not on letters: what is enough to confirm one?

The miniature lexicon backs CAR + PET = CARPET with past clues (vehicle, motor -> CAR;
favourite, dear -> PET; floor covering -> CARPET), all from one puzzle. Its thesaurus
adds links no past clue has: automobile -> CAR, rug -> CARPET, and a rival, CARPAL.
"""

from typing import Any

import pytest

from cryptic_agent.agent import charade
from cryptic_agent.agent.assemble import solve_by_code
from cryptic_agent.agent.charade import accepted_letters, charade_words, find_charades
from cryptic_agent.agent.fastpass import DefinitionHit, Span, fast_pass
from cryptic_agent.agent.verify import Status, verify
from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.models import normalize_phrase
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
    pattern: str | None = None,
) -> Status:
    return verify(
        ws, clue, "6", dictionary, lexicon=lexicon, exclude_urls=exclude_urls, pattern=pattern
    ).status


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
            "Vehicle today favourite floor covering",
            sheet(step("Vehicle today", "CAR"), step("favourite", "PET")),
            id="leftover word inside the fodder",
        ),
        pytest.param(
            "7 Vehicle favourite floor covering",
            sheet(step("7 Vehicle", "CAR"), step("favourite", "PET")),
            id="number inside the fodder",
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


@pytest.mark.parametrize(
    "clue",
    [
        "Vehicle-favourite floor covering",
        "Vehicle—favourite floor covering",
        "Vehicle/favourite floor covering",
        "Vehicle favourite...floor covering",
        "Vehicle favourite—floor covering",
    ],
)
def test_punctuation_between_words_does_not_matter(lexicon: Lexicon, clue: str) -> None:
    assert by_verify(sheet(*CAR_PET), clue, lexicon) == "confirmed"
    assert by_tier_0(clue, lexicon) == "CARPET"
    assert by_verify(sheet(*CAR_PET), clue, lexicon, WITH_RIVAL) == "pencilled"
    assert by_tier_0(clue, lexicon, WITH_RIVAL) is None


@pytest.mark.parametrize(
    "clue",
    ["Setter's 'well-known' café—so-so...", "Rock ’n’ roll, in 1990s ' 7/8 ½", "‘God’s’ a_b"],
)
def test_the_search_and_the_checks_split_a_clue_alike(clue: str) -> None:
    words = charade_words(clue)

    assert [normalize_phrase(w) for w in words] == normalize_phrase(clue).split()


def test_possessive_s_may_still_mean_is(lexicon: Lexicon) -> None:
    clue = "Vehicle’s favourite—floor covering"

    assert by_verify(sheet(step("Vehicle’s", "CAR"), CAR_PET[1]), clue, lexicon) == "confirmed"
    assert by_tier_0(clue, lexicon) == "CARPET"


def test_the_search_does_not_skip_a_number(lexicon: Lexicon) -> None:
    for clue, found in ((CLUE, ["CARPET"]), (f"7 {CLUE}", []), ("Vehicle 7 favourite rug", [])):
        charades = find_charades(clue, "6", CARPET, lexicon, strict=False)
        assert [c.answer for c in charades] == found


def test_crossing_letters_rule_out_a_rival(lexicon: Lexicon) -> None:
    ws = sheet(*CAR_PET)

    assert by_verify(ws, CLUE, lexicon, WITH_RIVAL, pattern="????E?") == "confirmed"
    assert by_verify(ws, CLUE, lexicon, WITH_RIVAL, pattern="C?R???") == "pencilled"


def test_an_excluded_puzzle_cannot_supply_a_rival(lexicon: Lexicon) -> None:
    ws, dictionary = sheet(*CAR_PET), Dictionary(["carpet", "car mat"])
    hidden = ("https://times.example/3/",)

    assert by_verify(ws, CLUE, lexicon, dictionary) == "pencilled"
    assert by_verify(ws, CLUE, lexicon, dictionary, exclude_urls=hidden) == "confirmed"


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


def test_only_one_definition(lexicon: Lexicon) -> None:
    # "For" is a link word, so no other rule objects to calling it a definition.
    ends = [{"text": "floor covering", "position": "end"}, {"text": "For", "position": "start"}]
    ws = sheet(*CAR_PET, definitions=ends)

    assert by_verify(ws, "For vehicle favourite floor covering", lexicon) == "pencilled"


def test_an_anagram_is_not_a_supported_part(lexicon: Lexicon) -> None:
    ws = sheet(step("arc", "CAR", "anagram"), step("favourite", "PET"))

    assert by_verify(ws, "Arc favourite floor covering", lexicon) == "pencilled"


def test_what_a_part_may_supply(lexicon: Lexicon) -> None:
    assert "AB" in accepted_letters("sailor", lexicon, ())  # three past clues
    assert "SALT" not in accepted_letters("sailor", lexicon, ())  # only one
    assert "THE" in accepted_letters("the", lexicon, ())
    assert accepted_letters("today", lexicon, ()) == set()  # too long to use as it is
    assert accepted_letters("a to", lexicon, ()) == set()  # two words
    assert accepted_letters("3D", lexicon, ()) == set()  # the 3 would be lost


def test_an_excluded_puzzle_supplies_no_abbreviation(lexicon: Lexicon) -> None:
    assert "CAR" in accepted_letters("banger", lexicon, ())
    assert accepted_letters("banger", lexicon, (CARPET_PUZZLE,)) == set()


def test_a_rival_may_be_two_words(lexicon: Lexicon) -> None:
    # (3,3): CAR PAL is as good as CAR PET, though neither is stored whole.
    words = Dictionary(["car", "pet"])
    ws = sheet(*CAR_PET)

    assert verify(ws, CLUE, "3,3", words, lexicon=lexicon).status == "confirmed"
    words_and_rival = Dictionary(["car", "pet", "pal"])
    assert verify(ws, CLUE, "3,3", words_and_rival, lexicon=lexicon).status == "pencilled"


def test_a_quote_after_the_possessive_does_not_hide_a_rival(lexicon: Lexicon) -> None:
    clue = "Vehicle ‘favourite’s’ floor covering"
    ws = sheet(CAR_PET[0], step("favourite’s", "PET"))

    assert by_verify(ws, clue, lexicon) == "confirmed"
    assert by_verify(ws, clue, lexicon, WITH_RIVAL) == "pencilled"


def test_the_first_parse_of_an_answer_is_kept(
    lexicon: Lexicon, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = DefinitionHit("CARPET", "floor covering", Span(2, 4), "past clues (1)")
    later = DefinitionHit("CARPET", "floor covering", Span(2, 4), "thesaurus")
    monkeypatch.setattr(charade, "definition_hits", lambda *a, **k: iter([first, later]))

    loose = find_charades(CLUE, "6", CARPET, lexicon, strict=False)

    assert [c.definition.source for c in loose] == ["past clues (1)"]
