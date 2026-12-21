"""When is an answer allowed to be CONFIRMED? These tests pin the rules down."""

from collections.abc import Collection
from typing import Any, cast

import pytest

from cryptic_agent.agent.verify import Verdict, verify
from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.lexicon.store import Evidence, Lexicon
from cryptic_agent.models import normalize_phrase
from cryptic_agent.tools.dictionary import Dictionary
from cryptic_agent.tools.wordplay import matches_pattern

DICTIONARY = Dictionary(["treason", "senator", "scrum", "pinch", "evergreen", "stand in", "bar"])
CLUE = "Senator arranged crime"


def worksheet(**overrides: Any) -> Worksheet:
    fields: dict[str, Any] = {
        "answer": "TREASON",
        "definitions": [{"text": "crime", "position": "end"}],
        "wordplay": [
            {
                "mechanism": "anagram",
                "indicator": "arranged",
                "fodder": "Senator",
                "produces": "TREASON",
                "explanation": "SENATOR rearranged",
            }
        ],
        "link_words": [],
        "confidence": "confirmed",
        "alternatives": [],
    }
    fields.update(overrides)
    return Worksheet.model_validate(fields)


def run(ws: Worksheet, clue: str = CLUE, enumeration: str = "7", **kw: Any) -> Verdict:
    return verify(ws, clue, enumeration, DICTIONARY, **kw)


def failed_names(verdict: Verdict) -> list[str]:
    return [c.name for c in verdict.failed()]


def test_a_fully_checked_parse_is_confirmed() -> None:
    verdict = run(worksheet())

    assert verdict.status == "confirmed"
    assert verdict.failed() == []


# --- things that keep an answer from being confirmed ------------------------------


def test_wrong_letters_for_an_anagram() -> None:
    step = worksheet().wordplay[0].model_copy(update={"fodder": "arranged crime"})

    verdict = run(worksheet(wordplay=[step]))

    assert verdict.status == "pencilled"
    # "Senator" now has no role either, so that check fails too.
    assert "wordplay: anagram of 'arranged crime'" in failed_names(verdict)


def test_definition_not_where_claimed() -> None:
    verdict = run(worksheet(definitions=[{"text": "crime", "position": "start"}]))

    assert verdict.status == "pencilled"
    assert failed_names(verdict) == ["definition 'crime'"]


def test_unexplained_clue_word() -> None:
    verdict = run(worksheet(), clue="Senator arranged our crime")

    assert verdict.status == "pencilled"
    assert "unexplained: ['our']" in verdict.failed()[0].detail


def test_link_words_count_as_roles() -> None:
    verdict = run(worksheet(link_words=["our"]), clue="Senator arranged our crime")

    assert verdict.status == "confirmed"


def test_indicator_not_in_clue() -> None:
    step = worksheet().wordplay[0].model_copy(update={"indicator": "broken"})

    assert run(worksheet(wordplay=[step])).status == "pencilled"


def test_model_doubt_is_respected() -> None:
    assert run(worksheet(confidence="pencilled")).status == "pencilled"


def test_unknown_word_is_not_confirmed() -> None:
    step = worksheet().wordplay[0].model_copy(update={"produces": "ATONERS"})

    verdict = run(worksheet(answer="ATONERS", wordplay=[step]))

    assert verdict.status == "pencilled"  # letters fit, but not a dictionary word


def two_step_sheet(anagram_makes: str, unchecked_makes: str) -> Worksheet:
    return worksheet(
        answer="CARPAL",
        definitions=[{"text": "floor covering", "position": "end"}],
        wordplay=[
            {
                "mechanism": "anagram",
                "indicator": "broken",
                "fodder": "arc",
                "produces": anagram_makes,
                "explanation": "ARC rearranged",
            },
            {
                "mechanism": "other",  # code can't check it, which alone doesn't block
                "indicator": None,
                "fodder": "friend",
                "produces": unchecked_makes,
                "explanation": "a synonym",
            },
        ],
    )


@pytest.mark.parametrize(
    ("anagram_makes", "unchecked_makes", "status"),
    [
        ("CAR", "PAL", "confirmed"),
        ("RAC", "PAL", "pencilled"),  # a valid anagram, but RAC + PAL isn't CARPAL
        ("CAR", "MATE", "pencilled"),
    ],
)
def test_checked_steps_must_also_build_the_answer(
    anagram_makes: str, unchecked_makes: str, status: str
) -> None:
    verdict = verify(
        two_step_sheet(anagram_makes, unchecked_makes),
        "Broken arc friend floor covering",
        "6",
        Dictionary(["carpal"]),
    )

    assert verdict.status == status


def test_a_word_cannot_have_two_roles() -> None:
    step = worksheet().wordplay[0].model_copy(update={"fodder": "crime", "produces": "MERIC"})
    ws = worksheet(answer="MERIC", wordplay=[step], link_words=["Senator"])

    verdict = run(ws, enumeration="5")

    role_check = next(c for c in verdict.checks if c.name == "every word has a role")
    assert role_check.passed is False
    assert "used more often than it appears: ['crime']" in role_check.detail


def test_a_repeated_clue_word_needs_a_role_each_time() -> None:
    verdict = run(worksheet(link_words=["in"]), clue="Senator in arranged in crime")

    assert verdict.status == "pencilled"
    assert "unexplained: ['in']" in verdict.failed()[0].detail


def test_and_lit_may_use_every_word_twice() -> None:
    # In an &lit clue the whole clue is the definition and also the wordplay.
    ws = worksheet(definitions=[{"text": "Senator arranged crime", "position": "whole"}])
    verdict = run(ws)

    assert next(c for c in verdict.checks if c.name == "every word has a role").passed


# --- when the wordplay fits several words, the definition must pick this one -----------

ANAGRAMS = Dictionary(["eros", "ores", "roes", "sore", "rose"])


def eros_sheet(answer: str) -> Worksheet:
    return worksheet(
        answer=answer,
        definitions=[{"text": "Love god's", "position": "start"}],
        wordplay=[
            {
                "mechanism": "anagram",
                "indicator": "sparkling",
                "fodder": "rose",
                "produces": answer,
                "explanation": "ROSE rearranged",
            }
        ],
    )


@pytest.mark.parametrize(
    ("answer", "status"),
    [("EROS", "confirmed"), ("SORE", "pencilled"), ("ORES", "pencilled")],
)
def test_ambiguous_wordplay_needs_the_definition(
    lexicon: Lexicon, answer: str, status: str
) -> None:
    # The miniature lexicon knows "Love god" -> EROS (and reads the 's as "is").
    verdict = verify(
        eros_sheet(answer), "Love god's sparkling rose", "4", ANAGRAMS, lexicon=lexicon
    )

    assert verdict.status == status


def test_ambiguous_wordplay_without_a_lexicon_is_never_confirmed() -> None:
    verdict = verify(eros_sheet("EROS"), "Love god's sparkling rose", "4", ANAGRAMS)

    assert verdict.status == "pencilled"


def test_excluded_puzzles_cannot_supply_the_definition(
    lexicon: Lexicon, guardian_urls: list[str]
) -> None:
    # All three "Love god" clues hidden: nothing left to tie the definition to EROS.
    verdict = verify(
        eros_sheet("EROS"),
        "Love god's sparkling rose",
        "4",
        ANAGRAMS,
        lexicon=lexicon,
        exclude_urls=[*guardian_urls, "https://times.example/1/"],
    )

    assert verdict.status == "pencilled"


def test_unambiguous_wordplay_needs_no_lexicon() -> None:
    verdict = run(worksheet())  # SENATOR has one anagram in this dictionary

    assert verdict.status == "confirmed"
    assert "definition means the answer" not in [c.name for c in verdict.checks]


# --- things that make an answer unsure ------------------------------------------------


def test_wrong_length_is_unsure() -> None:
    assert run(worksheet(), enumeration="6").status == "unsure"


def test_crossing_letters_contradict_the_answer() -> None:
    assert run(worksheet(), pattern="X??????").status == "unsure"
    assert run(worksheet(), pattern="T?E?S?N").status == "confirmed"


# --- mechanisms code can't check yet stay pencilled -----------------------------------


def test_double_definition_is_pencilled() -> None:
    ws = worksheet(
        answer="PINCH",
        definitions=[
            {"text": "Steal", "position": "start"},
            # "say" belongs to this definition: a pinch of salt, for example
            {"text": "small amount of salt, say", "position": "end"},
        ],
        wordplay=[],
    )

    verdict = run(ws, clue="Steal small amount of salt, say", enumeration="5")

    assert verdict.status == "pencilled"
    assert verdict.failed() == []


def test_synonym_charade_is_pencilled() -> None:
    ws = worksheet(
        answer="EVERGREEN",
        definitions=[{"text": "never unpopular", "position": "end"}],
        wordplay=[
            {
                "mechanism": "charade",
                "indicator": None,
                "fodder": "Always eco-friendly",
                "produces": "EVERGREEN",
                "explanation": "EVER (always) + GREEN (eco-friendly)",
            }
        ],
        link_words=["and"],
    )

    verdict = run(ws, clue="Always eco-friendly and never unpopular", enumeration="9")

    assert verdict.status == "pencilled"
    assert [c.passed for c in verdict.checks if c.name.startswith("wordplay:")] == [None]


# --- mechanical checks ---------------------------------------------------------------------


def test_hidden_word_with_a_split_indicator() -> None:
    ws = worksheet(
        answer="SCRUM",
        definitions=[{"text": "crowd", "position": "end"}],
        wordplay=[
            {
                "mechanism": "hidden_word",
                "indicator": "Serving of ... for",
                "fodder": "delicious crumble",
                "produces": "SCRUM",
                "explanation": "hidden in deliciouS CRUMble",
            }
        ],
    )

    verdict = run(ws, clue="Serving of delicious crumble for crowd", enumeration="5")

    assert verdict.status == "confirmed"


def test_acrostic_with_hyphenated_enumeration() -> None:
    ws = worksheet(
        answer="STANDIN",
        definitions=[{"text": "Locum", "position": "start"}],
        wordplay=[
            {
                "mechanism": "acrostic",
                "indicator": "openings for",
                "fodder": "some trainee and new doctors in Norfolk",
                "produces": "STANDIN",
                "explanation": "first letters",
            }
        ],
    )

    verdict = run(
        ws,
        clue="Locum openings for some trainee and new doctors in Norfolk",
        enumeration="5-2",
    )

    assert verdict.status == "confirmed"


@pytest.mark.parametrize(
    ("answer", "pattern", "fits"),
    [
        ("MERINGUES", "M?R?N?U?S", True),
        ("MERINGUES", "m_r_n_u_s", True),
        ("MERINGUES", "M.R.N.U.S", True),
        ("MERINGUES", "X?R?N?U?S", False),
        ("MERINGUES", "M?R?N", False),  # wrong length
    ],
)
def test_matches_pattern(answer: str, pattern: str, fits: bool) -> None:
    assert matches_pattern(answer, pattern) is fits


# --- deletions, and steps that work on an earlier step's letters ---------------------


class Thesaurus:
    """Stands in for the lexicon: links each definition to answers, nothing else."""

    def __init__(self, **links: str) -> None:
        self.links = {normalize_phrase(k.replace("_", " ")): v for k, v in links.items()}

    def definition_answers(
        self, phrase: str, *, length: int | None = None, exclude_urls: Collection[str] = ()
    ) -> list[Evidence]:
        return []

    def synonyms(self, phrase: str, *, length: int | None = None) -> list[str]:
        return [self.links[p]] if (p := normalize_phrase(phrase)) in self.links else []


def means(**links: str) -> Lexicon:
    return cast(Lexicon, Thesaurus(**links))


SUBTRACTIVE = "Trade documentaries with aim to leave without a partner"
WITH_UNESCORTED = Dictionary(["unescorted", "rain"])


def subtractive(
    deletion_fodder: str = "documentaries aim", left: str = "DOCUENTRES", **overrides: Any
) -> Worksheet:
    fields: dict[str, Any] = {
        "answer": "UNESCORTED",
        "definitions": [{"text": "without a partner", "position": "end"}],
        "wordplay": [
            {
                "mechanism": "deletion",
                "indicator": "to leave",
                "fodder": deletion_fodder,
                "produces": left,
                "explanation": "AIM taken out of DOCUMENTARIES",
            },
            {
                "mechanism": "anagram",
                "indicator": "Trade",
                "fodder": left,
                "produces": "UNESCORTED",
                "explanation": "those letters rearranged",
            },
        ],
        "link_words": ["with"],
    }
    fields.update(overrides)
    return worksheet(**fields)


def step_results(verdict: Verdict) -> list[bool | None]:
    return [c.passed for c in verdict.checks if c.name.startswith("wordplay:")]


def test_a_subtractive_anagram_is_confirmed_step_by_step() -> None:
    lexicon = means(without_a_partner="UNESCORTED")

    verdict = verify(subtractive(), SUBTRACTIVE, "10", WITH_UNESCORTED, lexicon=lexicon)

    assert verdict.status == "confirmed"
    assert step_results(verdict) == [True, True]  # DOCUENTRES needs no clue words of its own


@pytest.mark.parametrize(
    ("clue", "answer", "definition", "steps", "links"),
    [
        (
            "Pet leaving carpet makes tree",
            "CAR",
            "tree",
            [{"mechanism": "deletion", "indicator": "leaving", "fodder": "carpet pet",
              "produces": "CAR", "explanation": ""}],
            ["makes"],
        ),
        (
            "Heart cut for planet",
            "HEAR",
            "planet",
            [{"mechanism": "deletion", "indicator": "cut", "fodder": "heart",
              "produces": "HEAR", "explanation": ""}],
            ["for"],
        ),
    ],
)  # fmt: skip
def test_a_deletion_proves_letters_not_the_definition(
    clue: str, answer: str, definition: str, steps: list[dict[str, Any]], links: list[str]
) -> None:
    # The only real word the letters make, but "tree" isn't CAR and "planet" isn't HEAR.
    sheet = worksheet(
        answer=answer,
        definitions=[{"text": definition, "position": "end"}],
        wordplay=steps,
        link_words=links,
    )

    verdict = verify(sheet, clue, str(len(answer)), Dictionary([answer]), lexicon=means())

    assert step_results(verdict) == [True]
    assert verdict.status == "pencilled"


def test_a_subtractive_anagram_with_another_real_answer_needs_the_definition() -> None:
    both = Dictionary(["unescorted", "uncorseted"])  # same letters

    verdict = verify(subtractive(), SUBTRACTIVE, "10", both)

    assert verdict.status == "pencilled"


def test_a_step_built_on_unchecked_letters_is_unchecked() -> None:
    # "aims" isn't in the clue, so nothing proves DOCUENTRES; the anagram can't prove more.
    verdict = verify(subtractive("documentaries aims"), SUBTRACTIVE, "10", WITH_UNESCORTED)

    assert verdict.status == "pencilled"
    assert step_results(verdict)[1] is None


def test_a_deletion_the_code_cant_follow_says_how_to_fix_it() -> None:
    # The word "with" given as fodder: is it removed, or a link word? Code can't tell.
    verdict = verify(
        subtractive("documentaries with aim", link_words=[]),
        SUBTRACTIVE,
        "10",
        WITH_UNESCORTED,
    )

    assert verdict.status == "pencilled"
    assert any("the word and the word removed" in c.detail for c in verdict.checks)


def headless(fodder: str, produces: str) -> Worksheet:
    return worksheet(
        answer="RAIN",
        definitions=[{"text": "wet weather", "position": "end"}],
        wordplay=[
            {
                "mechanism": "deletion",
                "indicator": "headless",
                "fodder": fodder,
                "produces": produces,
                "explanation": "first letter removed",
            }
        ],
        link_words=["getting"],
    )


def test_a_headless_word_is_confirmed() -> None:
    clue = "Brain headless getting wet weather"

    lexicon = means(wet_weather="RAIN")

    verdict = verify(headless("Brain", "RAIN"), clue, "4", WITH_UNESCORTED, lexicon=lexicon)

    assert verdict.status == "confirmed"


@pytest.mark.parametrize(
    ("fodder", "produces"),
    [
        ("Brain", "BAIN"),  # a letter from the middle: code can't tell how
        ("Bird", "RAIN"),  # letters from a synonym of the fodder, not the fodder
    ],
)
def test_other_deletions_are_unchecked_never_failed(fodder: str, produces: str) -> None:
    clue = f"{fodder} headless getting wet weather"

    verdict = verify(headless(fodder, produces), clue, "4", WITH_UNESCORTED)

    assert step_results(verdict) == [None]  # can't tell, so it neither confirms nor blocks


def test_scattered_letters_come_out_only_before_an_anagram() -> None:
    alone = subtractive()
    deletion_only = alone.model_copy(update={"wordplay": alone.wordplay[:1]})

    verdict = verify(deletion_only, SUBTRACTIVE, "10", WITH_UNESCORTED)

    # A, I, M are scattered through DOCUMENTARIES: fine to shuffle next, not as an answer.
    assert step_results(verdict) == [None]


# --- where those meet the "pieces must join" and charade rules ----------------------


def step(mechanism: str, indicator: str | None, fodder: str, produces: str) -> dict[str, Any]:
    return {
        "mechanism": mechanism,
        "indicator": indicator,
        "fodder": fodder,
        "produces": produces,
        "explanation": "",
    }


def check_parse(
    clue: str,
    answer: str,
    definition: str,
    steps: list[dict[str, Any]],
    *real_words: str,
    links: tuple[str, ...] = (),
    **kw: Any,
) -> Verdict:
    """verify() a parse whose definition ends the clue."""
    sheet = worksheet(
        answer=answer,
        definitions=[{"text": definition, "position": "end"}],
        wordplay=steps,
        link_words=list(links),
    )
    return verify(sheet, clue, str(len(answer)), Dictionary([answer, *real_words]), **kw)


BEHEAD = step("deletion", "headless", "Brain", "RAIN")


def test_final_pieces_of_a_chain_must_join_into_the_answer() -> None:
    clue = "Brain headless turned over nothing special in African city"
    reverse = step("reversal", "turned", "RAIN", "NIAR")
    hidden = step("hidden_word", "special", "nothing", "OBI")

    verdict = check_parse(
        clue, "NIAROBI", "African city", [BEHEAD, reverse, hidden], links=("over", "in")
    )
    assert verdict.status == "pencilled"

    hidden = step("hidden_word", "special", "nothing", "THIN")
    verdict = check_parse(
        clue, "NAIROBI", "African city", [BEHEAD, reverse, hidden], links=("over", "in")
    )
    assert step_results(verdict) == [True, True, True]
    assert verdict.status == "pencilled"


@pytest.mark.parametrize("mechanism", ["other", "homophone", "container"])
def test_an_unchecked_step_on_checked_letters_never_confirms(mechanism: str) -> None:
    # The deletion is right, but nothing shows how RAIN became REIGN.
    steps = [BEHEAD, step(mechanism, "heard", "RAIN", "REIGN")]

    verdict = check_parse("Brain headless heard rule", "REIGN", "rule", steps)

    assert step_results(verdict) == [True, None]
    assert verdict.status == "pencilled"


def test_a_checked_step_elsewhere_cannot_vouch_for_a_chain_on_unchecked_letters() -> None:
    clue = "Bird almost upset some organ for nurse"
    steps = [
        step("deletion", "almost", "Bird", "TER"),  # TER(n): code can't see the synonym
        step("anagram", "upset", "TER", "RET"),
        step("hidden_word", "some", "organ", "GAN"),
    ]

    verdict = check_parse(clue, "RETGAN", "nurse", steps, links=("for",))

    assert step_results(verdict) == [None, None, True]
    assert verdict.status == "pencilled"


def test_letters_cannot_be_picked_out_of_an_anagram() -> None:
    # Arranged freely, "planet" could lose its ends to become almost anything.
    steps = [
        step("anagram", "broken", "planet", "PLEATN"),
        step("deletion", "cut", "PLEATN", "PLEAT"),
    ]

    verdict = check_parse("Broken planet cut fold", "PLEAT", "fold", steps)

    assert step_results(verdict) == [True, None]
    assert verdict.status == "pencilled"


@pytest.mark.parametrize(
    "steps",
    [
        [{**BEHEAD, "indicator": None}],
        [BEHEAD, step("anagram", None, "RAIN", "IRAN")],
    ],
)
def test_deletions_and_chained_steps_need_an_indicator(steps: list[dict[str, Any]]) -> None:
    answer = steps[-1]["produces"]
    links = () if steps[0]["indicator"] else ("headless",)

    verdict = check_parse("Brain headless country", answer, "country", steps, links=links)

    assert verdict.status == "pencilled"
    assert step_results(verdict)[-1] is None


@pytest.mark.parametrize(
    ("steps", "clue", "rival"),
    [
        ([step("deletion", "clipped", "Clamp", "CLAM")], "Clamp clipped shellfish", "LAMP"),
        (
            [
                step("deletion", "clipped", "Clamp", "CLAM"),
                step("anagram", "mixed", "CLAM", "CALM"),
            ],
            "Clamp clipped mixed shellfish",
            "PALM",
        ),
    ],
)
def test_another_way_to_delete_is_a_rival(
    steps: list[dict[str, Any]], clue: str, rival: str
) -> None:
    answer = steps[-1]["produces"]
    lexicon = means(shellfish=answer)

    assert check_parse(clue, answer, "shellfish", steps, lexicon=lexicon).status == "confirmed"
    verdict = check_parse(clue, answer, "shellfish", steps, rival)

    assert verdict.status == "pencilled"
    assert any(rival in c.detail for c in verdict.checks)


def test_an_anagram_must_rearrange_what_the_deletion_left() -> None:
    # PLANET less T is PLANE; writing it as PANEL must not turn PLANE into an anagram.
    steps = [
        step("deletion", "lacking", "planet t", "PANEL"),
        step("anagram", "wrecked", "PANEL", "PLANE"),
    ]

    verdict = check_parse("Wrecked planet lacking t flier", "PLANE", "flier", steps)

    assert verdict.status == "pencilled"
    assert step_results(verdict) == [True, False]


def test_a_deletion_beside_another_piece_needs_the_definition() -> None:
    # CLAM + S here, but LAMP + S is as good.
    steps = [
        step("deletion", "clipped", "Clamp", "CLAM"),
        step("acrostic", "first", "seen", "S"),
    ]

    verdict = check_parse("Clamp clipped first seen shellfish", "CLAMS", "shellfish", steps)

    assert all(step_results(verdict))
    assert verdict.status == "pencilled"


@pytest.mark.parametrize("mechanism", ["hidden_word", "deletion", "reversal", "anagram"])
def test_a_chained_step_must_change_the_letters(mechanism: str) -> None:
    steps = [BEHEAD, step(mechanism, "inside", "RAIN", "RAIN")]
    lexicon = means(wet_weather="RAIN")

    verdict = check_parse(
        "Brain headless inside wet weather", "RAIN", "wet weather", steps, lexicon=lexicon
    )

    assert step_results(verdict)[1] is not True  # False, or unchecked where nothing fits
    assert verdict.status == "pencilled"


def test_spacing_cannot_choose_letters_from_an_earlier_step() -> None:
    steps = [BEHEAD, step("acrostic", "initially", "RA IN", "RI")]

    verdict = check_parse("Brain headless initially island", "RI", "island", steps)

    assert step_results(verdict) == [True, False]


@pytest.mark.parametrize(
    "steps",
    [
        # a loop: each step claims the other's letters
        [step("reversal", "turned", "NIAR", "RAIN"), step("reversal", "back", "RAIN", "NIAR")],
        # a step that works on its own letters
        [step("deletion", "headless", "RAIN", "RAIN")],
        # nothing produced, nothing to build on
        [step("deletion", "headless", "Brain", ""), step("anagram", "turned", "", "RAIN")],
        # the letters DOCUENTRES from fodder that doesn't have them
        [step("deletion", "headless", "Brain", "IRAN"), step("reversal", "back", "IRAN", "RAIN")],
        # the same clue word as fodder twice
        [BEHEAD, {**BEHEAD, "indicator": "turned"}],
    ],
)
def test_letters_cannot_come_from_nowhere(steps: list[dict[str, Any]]) -> None:
    for answer in ("RAIN", "NIAR"):
        verdict = check_parse(
            "Brain headless turned back wet weather", answer, "wet weather", steps
        )
        assert verdict.status == "pencilled"


def test_one_steps_letters_cannot_be_used_twice(lexicon: Lexicon) -> None:
    # EROS once, from "Heros", may not supply both ER and OS.
    steps = [
        step("deletion", "headless", "Heros", "EROS"),
        step("hidden_word", "some", "EROS", "ER"),
        step("hidden_word", "part", "EROS", "OS"),
    ]
    clue = "Heros headless some in part love god"

    verdict = check_parse(clue, "EROS", "love god", steps, links=("in",), lexicon=lexicon)

    assert verdict.status == "pencilled"
    assert step_results(verdict) == [True, True, False]


def test_and_lit_does_not_let_a_deletion_use_words_outside_the_clue() -> None:
    sheet = worksheet(
        answer="RAIN",
        definitions=[{"text": "Headless wet weather", "position": "whole"}],
        wordplay=[{**BEHEAD, "indicator": "Headless"}],
    )

    verdict = verify(sheet, "Headless wet weather", "4", WITH_UNESCORTED)

    assert step_results(verdict) == [None]
    assert verdict.status == "pencilled"


def test_a_fodder_in_the_clue_is_clue_words_not_an_earlier_steps_letters() -> None:
    # TEN is also what the first step made, but both steps have their own clue words.
    clue = "Some intent ten returned for principle"
    steps = [
        step("hidden_word", "Some", "intent", "TEN"),
        step("reversal", "returned", "ten", "NET"),
    ]

    verdict = check_parse(clue, "TENNET", "principle", steps, links=("for",))

    assert verdict.status == "confirmed"


CAR_PET = [step("charade", None, "Vehicle", "CAR"), step("charade", None, "favourite", "PET")]


@pytest.mark.parametrize(
    ("clue", "steps"),
    [
        (
            "Vehicle favourite headless floor covering",
            [CAR_PET[0], step("deletion", "headless", "spet", "PET")],
        ),
        (
            "Vehicle favourite mixed floor covering",
            [
                CAR_PET[0],
                step("charade", None, "favourite", "TEP"),
                step("anagram", "mixed", "TEP", "PET"),
            ],
        ),
        # A charade part given letters instead of clue words: out of order, no evidence
        # needed from "favourite", and no role for it.
        ("Vehicle favourite floor covering", [*CAR_PET, step("charade", None, "CAR", "CARPET")]),
        (
            "Favourite vehicle floor covering",
            [CAR_PET[1], CAR_PET[0], step("charade", None, "PET", "CARPET")],
        ),
    ],
)
def test_a_charade_cannot_be_chained_or_mixed(
    lexicon: Lexicon, clue: str, steps: list[dict[str, Any]]
) -> None:
    alone = check_parse(
        "Vehicle favourite floor covering", "CARPET", "floor covering", CAR_PET, lexicon=lexicon
    )
    assert alone.status == "confirmed"  # the control: CAR + PET on its own

    verdict = check_parse(clue, "CARPET", "floor covering", steps, lexicon=lexicon)

    assert verdict.status == "pencilled"
