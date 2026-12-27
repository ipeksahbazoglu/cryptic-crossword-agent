"""Letters taken off the answer itself, CLOUD - C = LOUD: what is enough to confirm one?

The invented lexicon's past clues give haze -> CLOUD and noisy -> LOUD; "carbon" -> C is a
trusted abbreviation. Its thesaurus adds links no past clue has, which may only make rivals.
"""

from collections.abc import Collection
from typing import Any, cast

import pytest

from cryptic_agent.agent.assemble import solve_by_code
from cryptic_agent.agent.fastpass import fast_pass
from cryptic_agent.agent.takeaway import find_takeaways, takeaway_rivals
from cryptic_agent.agent.verify import Verdict, verify
from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.lexicon.build import read_curated_abbreviations
from cryptic_agent.lexicon.store import Evidence, Lexicon
from cryptic_agent.models import normalize_phrase
from cryptic_agent.tools.dictionary import Dictionary
from cryptic_agent.tutor.highlight import highlights

PUZZLE = "https://times.example/5/"  # the only source of every past clue below
WORDS = Dictionary(["cloud", "loud", "aloud", "clout", "cloudy", "blurs", "slur"])
CLUE = "Haze losing carbon is noisy"
Table = dict[str, list[str]]


class Lore:
    """Stands in for the lexicon; `hides` are the tables an excluded puzzle supplied."""

    def __init__(
        self,
        past: Table | None = None,
        thesaurus: Table | None = None,
        signals: dict[str, dict[str, int]] | None = None,
        hides: Collection[str] = ("past", "short", "signals"),
    ) -> None:
        self.past = {"haze": ["CLOUD"], "noisy": ["LOUD"]} | (past or {})
        self.short = {"carbon": ["C"], "100": ["C"]}
        self.thesaurus = thesaurus or {}
        self.signals = {"losing": {"deletion": 10, "anagram": 1}} | (signals or {})
        self.hides = hides

    def _hidden(self, table: str, exclude_urls: Collection[str]) -> bool:
        return table in self.hides and PUZZLE in exclude_urls

    def definition_answers(
        self, phrase: str, *, length: int | None = None, exclude_urls: Collection[str] = ()
    ) -> list[Evidence]:
        found = self.past.get(normalize_phrase(phrase), [])
        if self._hidden("past", exclude_urls):
            return []
        return [Evidence(a, 1) for a in found if length in (None, len(a))]

    def abbreviations(self, phrase: str, *, exclude_urls: Collection[str] = ()) -> list[Evidence]:
        if self._hidden("short", exclude_urls):
            return []
        return [Evidence(a, 3) for a in self.short.get(normalize_phrase(phrase), [])]

    def indicator_types(self, phrase: str, *, exclude_urls: Collection[str] = ()) -> list[Evidence]:
        if self._hidden("signals", exclude_urls):
            return []
        return [Evidence(t, n) for t, n in self.signals.get(normalize_phrase(phrase), {}).items()]

    def synonyms(self, phrase: str, *, length: int | None = None) -> list[str]:
        found = self.thesaurus.get(normalize_phrase(phrase), [])
        return [term for term in found if length in (None, len(term))]


def lore(**kw: Any) -> Lexicon:
    return cast(Lexicon, Lore(**kw))


def sheet(
    fodder: str = "carbon noisy",
    indicator: str | None = "losing",
    links: tuple[str, ...] = ("is",),
    **more: Any,
) -> Worksheet:
    step = {
        "mechanism": "deletion",
        "indicator": indicator,
        "fodder": fodder,
        "produces": "CLOUD",
        "explanation": "",
    }
    fields: dict[str, Any] = {
        "answer": "CLOUD",
        "definitions": [{"text": "Haze", "position": "start"}],
        "wordplay": [step],
        "link_words": links,
        "confidence": "confirmed",
        "alternatives": [],
    }
    return Worksheet.model_validate(fields | more)


def _start(text: str) -> dict[str, str]:
    return {"text": text, "position": "start"}


def checked(ws: Worksheet, clue: str = CLUE, lexicon: Lexicon | None = None, **kw: Any) -> Verdict:
    return verify(ws, clue, "5", WORDS, lexicon=lexicon or lore(), **kw)


def by_tier_0(clue: str = CLUE, lexicon: Lexicon | None = None, **kw: Any) -> str | None:
    lexicon = lexicon or lore()
    solved = solve_by_code(fast_pass(clue, "5", WORDS, lexicon, **kw), WORDS, lexicon, **kw)
    return solved[1].answer if solved else None


@pytest.mark.parametrize(
    ("clue", "ws"),
    [
        pytest.param(CLUE, sheet(), id="removed letters, then the remainder"),
        pytest.param(CLUE, sheet("noisy carbon"), id="fodder named the other way round"),
        pytest.param(
            "Haze losing carbon can still be noisy",
            sheet(links=("can still be",)),
            id="can still be: links before the remainder",
        ),
    ],
)
def test_a_supported_takeaway_is_confirmed(clue: str, ws: Worksheet) -> None:
    assert checked(ws, clue).status == "confirmed"
    assert by_tier_0(clue) == "CLOUD"


@pytest.mark.parametrize(
    ("clue", "ws"),
    [
        pytest.param("Haze losing carbon today is noisy", sheet(links=("today", "is")), id="word"),
        pytest.param("Haze can losing carbon noisy", sheet(links=("can",)), id="can elsewhere"),
        pytest.param("Haze is noisy losing carbon", sheet(), id="remainder before the indicator"),
        pytest.param("Haze carbon losing noisy", sheet(links=()), id="removed before indicator"),
        pytest.param("Haze losing carbon is", sheet("carbon", links=("is",)), id="no remainder"),
        pytest.param(
            "Noisy losing carbon is haze",
            sheet(definitions=[{"text": "haze", "position": "end"}], fodder="Noisy carbon"),
            id="definition at the end",
        ),
    ],
)
def test_other_readings_stay_pencilled(clue: str, ws: Worksheet) -> None:
    assert checked(ws, clue).status == "pencilled"
    assert by_tier_0(clue) is None


@pytest.mark.parametrize(
    "known",
    [
        pytest.param({"past": {"haze": []}, "thesaurus": {"haze": ["CLOUD"]}}, id="definition"),
        pytest.param({"past": {"noisy": []}, "thesaurus": {"noisy": ["LOUD"]}}, id="remainder"),
        pytest.param({"signals": {"losing": {"anagram": 11, "deletion": 10}}}, id="indicator of"),
        pytest.param({"signals": {"losing": {"deletion": 9}}}, id="indicator seen too rarely"),
    ],
)
def test_weak_evidence_is_not_enough(known: dict[str, Any]) -> None:
    verdict = checked(sheet(), lexicon=lore(**known))

    assert verdict.status == "pencilled"
    assert verdict.failed() == []  # unproven, not wrong
    assert by_tier_0(lexicon=lore(**known)) is None


@pytest.mark.parametrize("hides", ["past", "short", "signals"])
def test_each_lookup_respects_excluded_puzzles(hides: str) -> None:
    lexicon = lore(hides=(hides,))

    assert checked(sheet(), lexicon=lexicon).status == "confirmed"
    assert checked(sheet(), lexicon=lexicon, exclude_urls=(PUZZLE,)).status == "pencilled"
    assert by_tier_0(lexicon=lexicon, exclude_urls=(PUZZLE,)) is None


@pytest.mark.parametrize(
    ("rival", "thesaurus"),
    [
        # Each known only to the thesaurus: too weak to accept, enough to block.
        pytest.param("CLOUT", {"haze": ["CLOUT"], "carbon": ["UT"], "noisy": ["CLO"]}, id="same"),
        pytest.param("ALOUD", {"noisy": ["ALOUD"], "haze": ["ALOUDC"]}, id="usual deletion"),
        pytest.param("ALOUD", {"noisy": ["ALOUD"], "haze": ["ALOUDS"]}, id="endless"),
        pytest.param("ALOUD", {"noisy": ["ALOUD"], "haze": ["ALCOUD"]}, id="usual, by name"),
        pytest.param("ALOUD", {"haze": ["ALOUD"]}, id="headless answer"),
        pytest.param("CLOUT", {"haze": ["CLOUT"], "is noisy": ["CLOU"]}, id="endless answer"),
        pytest.param(
            "CLOUT", {"haze": ["CLOUT"], "losing carbon": ["CL"], "noisy": ["OUT"]}, id="charade"
        ),
        pytest.param(
            "CLOUT", {"haze": ["CLOUT"], "losing": ["CT"], "noisy": ["LOU"]}, id="container"
        ),
    ],
)
def test_a_rival_blocks_the_answer(rival: str, thesaurus: Table) -> None:
    verdict = checked(sheet(), lexicon=lore(thesaurus=thesaurus))

    assert verdict.status == "pencilled"
    assert any(rival in c.detail for c in verdict.checks if c.name == "deletion is certain")
    assert by_tier_0(lexicon=lore(thesaurus=thesaurus)) is None


def test_a_rival_made_of_the_clues_own_letters_blocks() -> None:
    # ALOUD without "a" is LOUD, but "slate" mixed is also TALES.
    clue, words = "Slate losing a noisy", Dictionary(["aloud", "tales"])
    ws = sheet("a noisy", links=(), answer="ALOUD", definitions=[_start("Slate")])
    ws = ws.model_copy(
        update={"wordplay": [ws.wordplay[0].model_copy(update={"produces": "ALOUD"})]}
    )

    def status(noisy: list[str]) -> str:
        lexicon = lore(past={"slate": ["ALOUD"], "noisy": noisy})
        return verify(ws, clue, "5", words, lexicon=lexicon).status

    assert status(["LOUD"]) == "confirmed"
    assert status(["LOUD", "TALES"]) == "pencilled"

    # Nor may tier 0 take TALES, as if it were the only answer.
    lexicon = lore(past={"slate": ["ALOUD"], "noisy": ["LOUD", "TALES"]})
    assert solve_by_code(fast_pass(clue, "5", words, lexicon), words, lexicon) is None


def test_the_enumeration_settles_which_end_is_the_definition() -> None:
    # Four letters: LOUD, noisy, by the usual deletion. Never confirmed as a takeaway.
    assert find_takeaways(CLUE, "4", WORDS, lore()) == []
    assert takeaway_rivals(CLUE, "4", WORDS, lore()) == {"LOUD"}
    assert takeaway_rivals(CLUE, "5", WORDS, lore()) == {"CLOUD"}


def test_crossing_letters_reach_both_searches() -> None:
    thesaurus = {"haze": ["CLOUT"], "noisy": ["LOUT"]}

    assert find_takeaways(CLUE, "5", WORDS, lore(), pattern="????T") == []
    verdict = checked(sheet(), lexicon=lore(thesaurus=thesaurus), pattern="????D")
    assert verdict.status == "confirmed"


def test_two_supported_answers_go_past_tier_0() -> None:
    lexicon = lore(past={"haze": ["CLOUD", "CLOUT"], "noisy": ["LOUD", "LOUT"]})

    assert {t.answer for t in find_takeaways(CLUE, "5", WORDS, lexicon)} == {"CLOUD", "CLOUT"}
    assert by_tier_0(lexicon=lexicon) is None


@pytest.mark.parametrize(
    "ws",
    [
        pytest.param(sheet(answer="CLOUT"), id="another answer"),
        pytest.param(sheet(indicator="losing carbon", fodder="noisy"), id="another indicator"),
        pytest.param(sheet(indicator=None, links=("losing", "is")), id="no indicator"),
        pytest.param(sheet("carbon"), id="remainder left out"),
        pytest.param(sheet(links=("is", "noisy")), id="a word used twice"),
        pytest.param(sheet(links=()), id="a word left out"),
        pytest.param(
            sheet(
                definitions=[
                    {"text": "Haze", "position": "start"},
                    {"text": "noisy", "position": "end"},
                ]
            ),
            id="two definitions",
        ),
        pytest.param(sheet(confidence="pencilled"), id="the model is unsure"),
    ],
)
def test_the_worksheet_must_state_the_reading_code_found(ws: Worksheet) -> None:
    assert checked(ws).status == "pencilled"


@pytest.mark.parametrize(
    ("words", "enumeration", "known"),
    [
        pytest.param(["loucd"], "5", {}, id="the same letters elsewhere"),
        pytest.param(["loc", "ud"], "3,2", {}, id="real only word by word"),
        pytest.param(
            ["loduc"],
            "5",
            {"past": {"noisy": ["LOUD", "LODU"]}},
            id="another remainder",
        ),
        pytest.param(["bloud"], "5", {"thesaurus": {"carbon": ["B"]}}, id="other letters"),
    ],
)
def test_removed_letters_that_fit_elsewhere_make_a_rival(
    words: list[str], enumeration: str, known: dict[str, Any]
) -> None:
    # No definition links the rival: the lexicon may simply not know what it means.
    both, lexicon = Dictionary(["cloud", *words]), lore(**known)

    def status(pattern: str | None = None, dictionary: Dictionary = both) -> str:
        return verify(
            sheet(), CLUE, enumeration, dictionary, pattern=pattern, lexicon=lexicon
        ).status

    assert status() == "pencilled"
    assert status(dictionary=Dictionary(["cloud"])) == "confirmed"
    assert status(pattern="CL???") == "confirmed"  # the crossing letters settle it


def test_a_rival_remainder_respects_excluded_puzzles() -> None:
    class OneHidden(Lore):  # the excluded puzzle is the only one that calls LODU noisy
        def definition_answers(
            self, phrase: str, *, length: int | None = None, exclude_urls: Collection[str] = ()
        ) -> list[Evidence]:
            found = super().definition_answers(phrase, length=length)
            return [e for e in found if not (exclude_urls and e.value == "LODU")]

    lexicon = cast(Lexicon, OneHidden(past={"noisy": ["LOUD", "LODU"]}, hides=()))
    words = Dictionary(["cloud", "loduc"])

    def status(**kw: Any) -> str:
        return verify(sheet(), CLUE, "5", words, lexicon=lexicon, **kw).status

    assert status() == "pencilled"
    assert status(exclude_urls=(PUZZLE,)) == "confirmed"


def test_a_rival_must_explain_the_words_on_both_sides_of_it() -> None:
    # CLOUT headless is LOUT, from "carbon"; but then "losing" and "is noisy" both say nothing.
    lexicon = lore(thesaurus={"haze": ["CLOUT"], "carbon": ["LOUT"]})

    assert checked(sheet(), lexicon=lexicon).status == "confirmed"


@pytest.mark.parametrize(
    ("clue", "steps", "past"),
    [
        pytest.param(
            "Haze losing carbon noisy",
            [("charade", None, "losing carbon", "CLO"), ("charade", None, "noisy", "UT")],
            {"losing carbon": ["CLO"], "noisy": ["UT", "LOUD"], "haze": ["CLOUT", "CLOUD"]},
            id="charade: CLO + UT",
        ),
        pytest.param(
            "Haze mine losing carbon noisy",
            [("container", "losing", "mine carbon noisy", "CLOUT")],
            {"mine": ["CT"], "carbon noisy": ["LOU"], "haze": ["CLOUT"], "haze mine": ["CLOUD"]},
            id="container: C(LOU)T",
        ),
    ],
)
def test_a_supported_takeaway_blocks_other_mechanisms(
    clue: str, steps: list[tuple[str, str | None, str, str]], past: Table
) -> None:
    keys = ("mechanism", "indicator", "fodder", "produces", "explanation")
    wordplay = [dict(zip(keys, (*step, ""), strict=True)) for step in steps]
    ws = sheet(answer="CLOUT", links=(), wordplay=wordplay)

    def status(**signals: int) -> str:
        return checked(ws, clue, lore(past=past, signals={"losing": signals})).status

    assert status(container=10, deletion=9) == "confirmed"
    assert status(container=10, deletion=10) == "pencilled"  # CLOUD less C is LOUD


def test_a_rival_may_use_a_clue_word_as_it_is() -> None:
    # "Noisy" might be ARBON, a headless "carbon".
    words, lexicon = Dictionary(["cloud", "arbon"]), lore(thesaurus={"noisy": ["ARBON"]})

    assert verify(sheet(), CLUE, "5", words, lexicon=lexicon).status == "pencilled"


def test_the_strict_search_needs_every_part_in_order_and_from_past_clues() -> None:
    def found(clue: str, **kw: Any) -> list[str]:
        return [t.answer for t in find_takeaways(clue, "5", WORDS, lore(**kw))]

    assert set(found(CLUE)) == {"CLOUD"}
    assert found("When losing carbon is noisy haze") == []  # definition at the end
    assert found("Haze losing soot is noisy", thesaurus={"soot": ["C"]}) == []
    assert found("The losing carbon noisy it", past={"it": ["CLOUD"]}) == []  # even a link word
    assert found("Haze is noisy losing carbon") == []
    assert found("Haze losing noisy carbon") == []
    assert found("Haze carbon losing noisy") == []
    assert found("Haze losing carbon today noisy") == []
    assert found(CLUE, past={"noisy": []}, thesaurus={"noisy": ["LOUD"]}) == []


def test_the_remainder_needs_a_past_clue_not_an_abbreviation() -> None:
    lexicon = Lore(past={"noisy": []})
    lexicon.short["noisy"] = ["LOUD"]

    assert checked(sheet(), lexicon=cast(Lexicon, lexicon)).status == "pencilled"


def test_the_remainder_respects_excluded_puzzles() -> None:
    # The definition is known from another puzzle too, so only the remainder is hidden.
    class Mixed(Lore):
        def definition_answers(self, phrase: str, **kw: Any) -> list[Evidence]:
            if phrase.lower() == "haze":
                kw["exclude_urls"] = ()
            return super().definition_answers(phrase, **kw)

    lexicon = cast(Lexicon, Mixed(hides=("past",)))
    assert checked(sheet(), lexicon=lexicon).status == "confirmed"
    assert checked(sheet(), lexicon=lexicon, exclude_urls=(PUZZLE,)).status == "pencilled"


def test_the_indicator_must_be_the_one_code_found() -> None:
    clue, lexicon = "Haze today losing carbon is noisy", lore(past={"haze today": ["CLOUD"]})

    assert checked(sheet(definitions=[_start("Haze today")]), clue, lexicon).status == "confirmed"
    assert checked(sheet(indicator="today losing"), clue, lexicon).status == "pencilled"


def test_an_indicator_that_names_no_letters_is_not_enough() -> None:
    signals = {w: {"deletion": 40} for w in ("short", "short of", "leaves", "leaving", "ignored")}
    lexicon = lore(signals=signals)

    for word in ("short", "leaves", "leaving", "ignored"):
        assert by_tier_0(f"Haze {word} carbon is noisy", lexicon) is None
    assert by_tier_0("Haze short of carbon is noisy", lexicon) == "CLOUD"


def test_a_definition_may_carry_an_s() -> None:
    assert by_tier_0("Haze's losing carbon noisy") == "CLOUD"


def test_the_verdict_names_what_is_left_for_the_tutor_to_keep_back() -> None:
    assert checked(sheet()).remainders == ("LOUD",)
    assert checked(sheet(fodder="carbon")).remainders == ()

    two = lore(past={"haze": ["CLOUD"], "noisy": ["LOUD", "CLOU"], "carbon": ["D"]})
    assert checked(sheet(), lexicon=two).remainders == ("CLOU", "LOUD")


def test_a_sign_or_number_is_never_accounted_for() -> None:
    assert checked(sheet("£ carbon noisy"), "Haze losing £ carbon is noisy").status == "pencilled"
    assert checked(sheet("100 noisy"), "Haze losing 100 is noisy").status == "pencilled"


def test_a_blocked_takeaway_does_not_leave_its_rival_the_only_answer() -> None:
    # The charade CLO + UT is supported too: verify() blocks CLOUD, so CLOUT must not win.
    lexicon = lore(past={"haze": ["CLOUD", "CLOUT"], "losing carbon": ["CLO"], "is noisy": ["UT"]})

    assert checked(sheet(), lexicon=lexicon).status == "pencilled"
    assert by_tier_0(lexicon=lexicon) is None


def test_can_and_still_are_links_only_in_a_takeaway() -> None:
    words = Dictionary(["cloud"])
    ws = sheet(
        links=("can", "still"),
        wordplay=[
            {
                "mechanism": "anagram",
                "indicator": "mixed",
                "fodder": "could",
                "produces": "CLOUD",
                "explanation": "",
            }
        ],
    )
    verdict = verify(ws, "Haze can still mixed could", "5", words, lexicon=lore())

    assert verdict.status == "pencilled"


def test_the_removed_letters_must_leave_the_remainder() -> None:
    assert checked(sheet(), lexicon=lore(past={"noisy": ["LOUDER", "CLOU"]})).status == "pencilled"


def test_tier_0_gives_the_tutor_every_part_but_not_the_remainder() -> None:
    clue = "Haze losing carbon can still be noisy"
    solved = solve_by_code(fast_pass(clue, "5", WORDS, lore()), WORDS, lore())

    assert solved is not None
    assert highlights(clue, solved[0]) == {"definition": [0], "indicator": [1], "fodder": [2, 6]}
    assert "LOUD" not in solved[0].wordplay[0].explanation.replace("CLOUD", "")


def test_the_common_single_letters_are_on_the_curated_list() -> None:
    curated = set(read_curated_abbreviations())

    assert {("power", "P"), ("university", "U"), ("year", "Y")} <= curated
    assert len(curated) == len(list(read_curated_abbreviations()))  # none listed twice
