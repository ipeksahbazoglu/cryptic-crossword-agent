"""A clue typed with its length is opened by code, whatever the model makes of the message;
and with no clue open, nothing is solved in a reply."""

from typing import Any

import pytest

from cryptic_agent.llm.client import Completion, LLMError, Usage
from cryptic_agent.tutor import prompts
from cryptic_agent.tutor.chat import LOST, NOT_ALL
from tests.tutor.test_tutor import Page, both, page, say, want

__all__ = ["page"]  # the fixture

CLUE = "Calm small town surrounded by Greek coast"  # invented; its last word fits its length
TYPED = f"{CLUE} (5)"
DOWN = LLMError("not solved here")


def opened(page: Page) -> str | None:
    return " ".join(page.state["words"]) if page.clue else None


def with_clue(page: Page, state: str) -> Page:
    if state != "none":
        page.practice().session.finished = state == "finished"
    return page.look()


@pytest.mark.parametrize("state", ["none", "finished", "unfinished"])
@pytest.mark.parametrize(
    "reading",
    [
        want("talk"),  # seen live
        both(),
        want("own_clue"),
        want("own_clue", clue=CLUE),  # without the length they typed
        want("own_clue", clue="Calm little town", length="5"),
        want("show_part", part="technique"),
        Completion("not json", [], "read", Usage()),
    ],
)
def test_a_bare_clue_is_opened_whatever_the_reading(
    page: Page, state: str, reading: Completion
) -> None:
    with_clue(page, state).replies(reading, DOWN).say(TYPED)
    assert opened(page) == CLUE and len(page.state["cells"]) == 5
    assert len(page.llm.requests) == 2  # the reading and the solver: no second reply


def test_opening_gives_one_introduction(page: Page) -> None:
    page.practice().replies(want("show_part", part="technique")).say("Crime of broken Senator (7)")
    assert len(page.messages) == 1 and "every step checks out" in page.last["text"]
    assert NOT_ALL not in page.last["text"]


@pytest.mark.parametrize(
    ("text", "clue", "length"),
    [
        (f"try this clue: {TYPED}", CLUE, 5),
        (f"try this clue\n{TYPED}", CLUE, 5),
        (f"{TYPED}\nthanks!", CLUE, 5),
        (f"{CLUE}\n(5)", CLUE, 5),
        (f"{CLUE} [5].", CLUE, 5),
        (f"{CLUE} (5 letters)", CLUE, 5),
        (f"{CLUE} (3, 2)", CLUE, 5),
        (f"can you help with “{TYPED}”?", CLUE, 5),
        (f'can you help with "{CLUE}" (5)?', CLUE, 5),
        (f"what about '{CLUE}' (5)", CLUE, 5),
        (f"can you solve this: {TYPED}?", CLUE, 5),
        (f"12 {TYPED}", CLUE, 5),
        (f"12a {TYPED}", CLUE, 5),
        (f"12. {TYPED}", CLUE, 5),
        (f"3 down: {TYPED}", CLUE, 5),
        (TYPED.upper(), CLUE.upper(), 5),
        ("Calm town? (5)", "Calm town?", 5),
        ("50 men in a boat (5)", "50 men in a boat", 5),
        ("Filthy den (9)", "Filthy den", 9),  # as many letters as the answer
        ("Calm band: girl (5)", "Calm band: girl", 5),  # what follows is no clue
        ("Girl's calm 'hello' (5)", "Girl's calm 'hello'", 5),
        ("Agency found by NASA (4)", "Agency found by NASA", 4),
    ],
)
def test_ways_to_type_a_clue(page: Page, text: str, clue: str, length: int) -> None:
    page.replies(want("talk"), DOWN).say(text)
    assert opened(page) == clue and len(page.state["cells"]) == length


@pytest.mark.parametrize("state", ["none", "finished", "unfinished"])
@pytest.mark.parametrize(
    "text",
    [
        "NERO (4)",
        "is it carpet (6)?",
        "is it carpet (6)",
        "is it a car pet (3,3)",
        "hint (5)",
        "what does the number in brackets mean, like (5)?",
        "I began solving these last spring (2024)",
        f"{CLUE}, 5 letters",  # can't be told from "I have a clue, 5 letters"
        CLUE,
        "what is an anagram?",
    ],
)
def test_what_is_not_a_clue_gets_a_reply(page: Page, state: str, text: str) -> None:
    before = opened(with_clue(page, state))
    page.replies(want("talk"), say("Hm.")).say(text)
    assert opened(page) == before and page.last["text"] == "Hm."
    assert "couldn't be done" not in page.prompt()


@pytest.mark.parametrize("finished", [True, False])
@pytest.mark.parametrize(
    "text",
    [
        "is it an anagram of rambles (7)?",
        "it must be an anagram of rambles (7)",
        "Little glass balls from muddled rambles (7)",
        "I think it could be NERO (4)",
        "I now see why: they are called marbles (7)",
    ],
)
def test_talk_about_the_open_clue_opens_nothing(page: Page, text: str, finished: bool) -> None:
    page.practice().session.finished = finished
    page.look().replies(want("talk"), say("Hm.")).say(text)
    assert page.state["practice"] == 0 and page.last["text"] == "Hm."


def test_a_guess_the_model_recognised_is_no_clue(page: Page) -> None:
    page.practice().replies(want("submit_guess", word="baubles"), say("No."))
    page.say("perhaps they're baubles (7)")
    assert page.state["practice"] == 0 and page.messages[0]["text"] == "It's not BAUBLES."


def test_a_request_for_a_practice_clue_is_left_to_the_model(page: Page) -> None:
    page.replies(want("practice_clue")).say("something longer please (9)")
    assert page.state["practice"] == 0


def test_a_guess_before_the_clue_is_still_judged(page: Page) -> None:
    steps = both(want("talk"), want("submit_guess", word="marbles"))
    page.practice().replies(steps, DOWN).say(f"so it's marbles! next:\n{TYPED}")
    assert page.messages[0]["text"] == "Yes, MARBLES is right."
    assert opened(page) == CLUE and page.chat.past[0].finished


def test_a_guess_after_the_clue_is_not_for_the_one_they_leave(page: Page) -> None:
    page.practice().replies(want("submit_guess", word="baubles"), DOWN)
    page.say(f"{TYPED}\nis it baubles")
    assert opened(page) == CLUE and page.chat.past[0].wrong_guesses == 0


@pytest.mark.parametrize("state", ["none", "unfinished"])
def test_letters_beside_the_clue_go_into_it(page: Page, state: str) -> None:
    letters: dict[str, Any] = {"letters": [(1, "T")]}
    with_clue(page, state).replies(want("known_letters", **letters), DOWN)
    page.say(f"starts with T\n{TYPED}")
    assert opened(page) == CLUE and page.state["cells"][0] == "T"


def test_with_no_clue_open_the_model_is_told_not_to_solve(page: Page) -> None:
    page.replies(say("What's the whole clue?")).say("a word for calm, in a Greek coast")
    assert page.llm.requests[-1]["messages"][-1]["content"] == prompts.REPLY_NO_CLUE
    assert "how many letters" in prompts.REPLY_NO_CLUE and "general question" in (
        prompts.REPLY_NO_CLUE
    )

    page.practice().replies(say("Hm.")).say("hm")
    assert prompts.REPLY_NO_CLUE not in page.llm.requests[-1]["messages"][-1]["content"]


def test_internal_names_are_never_shown(page: Page) -> None:
    named = say("Shall we run a `verify_parse` on that parse?")  # seen live
    page.practice().replies(named, say("Shall I check that?")).say("hm")
    assert page.last["text"] == "Shall I check that?"

    page.replies(named, named).say("hm")
    assert page.last["text"] == LOST


@pytest.mark.parametrize("text", ["So far: T_E_S_N.", "Look: _ar_les", "Let's find anagrams."])
def test_gaps_and_plain_words_are_not_internal_names(page: Page, text: str) -> None:
    page.practice().replies(say(text)).say("hm")
    assert page.last["text"] == text
