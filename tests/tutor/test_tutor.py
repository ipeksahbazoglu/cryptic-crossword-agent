"""The tutor end to end through its web API, with a scripted model and a tiny lexicon."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cryptic_agent.agent.tools import Toolbox
from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.llm.client import (
    Completion,
    InvalidToolCallError,
    LLMError,
    RateLimitedError,
    ScriptedLLM,
    ToolCall,
    Usage,
)
from cryptic_agent.tools.dictionary import Dictionary
from cryptic_agent.tutor.chat import (
    FALLBACKS,
    MAX_ROUNDS,
    MAX_SESSIONS,
    OUT_OF_QUOTA,
    PROGRESS,
    TROUBLE,
    UNLOCKED,
    Tutor,
)
from cryptic_agent.tutor.practice import practice_clues
from cryptic_agent.tutor.web import create_app

PROVEN = {  # the test lexicon has "Crime" -> TREASON
    "answer": "TREASON",
    "definitions": [{"text": "crime", "position": "end"}],
    "wordplay": [
        {
            "mechanism": "anagram",
            "indicator": "arranged",
            "fodder": "Senator",
            "produces": "TREASON",
            "explanation": "",
        }
    ],
    "link_words": [],
    "confidence": "confirmed",
    "alternatives": [],
}
# "Senator arranged wrongdoing": the letters work, but no past clue backs the definition.
UNPROVEN = PROVEN | {"definitions": [{"text": "wrongdoing", "position": "end"}]}


def say(text: str) -> Completion:
    return Completion(text, [], "stop", Usage(100, 20))


def call(name: str, **arguments: Any) -> Completion:
    return Completion("", [ToolCall("c1", name, arguments)], "tool_calls", Usage(100, 20))


class Page:
    """What the browser does: start a clue, take turns, keep the latest state."""

    def __init__(self, llm: ScriptedLLM, lexicon_path: Path) -> None:
        self.llm = llm
        self.tutor = Tutor(llm, Dictionary(["treason", "senator", "carpet"]), lexicon_path)
        self.http = TestClient(create_app(self.tutor), base_url="http://127.0.0.1")
        self.state: dict[str, Any] = {}
        self.messages: list[dict[str, Any]] = []

    def practice(self, seen: list[int] | None = None) -> "Page":
        self.state = self.http.post("/api/practice", json={"seen": seen or []}).json()
        return self.turn("start")

    def own(self, clue: str = "Senator arranged wrongdoing", enumeration: str = "7") -> "Page":
        response = self.http.post("/api/clue", json={"clue": clue, "enumeration": enumeration})
        self.state = response.json()
        return self.turn("start")

    def turn(self, action: str, text: str = "") -> "Page":
        response = self.http.post(
            f"/api/sessions/{self.state['id']}/turn", json={"action": action, "text": text}
        )
        assert response.status_code == 200, response.text
        self.messages, self.state = response.json()["messages"], response.json()["state"]
        return self

    def replies(self, *replies: Completion | Exception) -> "Page":
        self.llm.replies.extend(replies)
        return self

    @property
    def options(self) -> list[str]:
        return [o["id"] for o in self.state["options"]]

    @property
    def last(self) -> dict[str, Any]:
        return self.messages[-1]

    def prompt(self, request: int = -1) -> str:
        """Everything the model was sent in one call."""
        return json.dumps(self.llm.requests[request]["messages"], ensure_ascii=False)


@pytest.fixture
def page(lexicon_path: Path) -> Page:
    return Page(ScriptedLLM([]), lexicon_path)


def unsolved(page: Page) -> Page:
    """A clue the solver could only pencil in."""
    sheet = say(json.dumps(UNPROVEN))
    agent = call("submit_answer", **UNPROVEN)
    page.replies(sheet, agent).own()
    page.llm.requests.clear()
    return page


# --- practice: the parse is known ---


def test_practice_offers_the_parts_this_clue_has(page: Page) -> None:
    anagram = page.practice()
    assert anagram.options == [
        "definition", "indicator", "fodder", "technique", "letter", "reveal",
    ]  # fmt: skip
    assert anagram.state["known"] and anagram.state["highlights"] == {}
    assert page.llm.requests == []  # starting costs nothing


def test_options_differ_by_clue(page: Page) -> None:
    by_answer = {}
    for i, clue in enumerate(practice_clues()):
        others = [n for n in range(len(practice_clues())) if n != i]
        by_answer[clue.worksheet.answer] = page.practice(others).options

    assert "blocks" in by_answer["BUTTERCUP"] and "indicator" not in by_answer["BUTTERCUP"]
    assert "blocks" in by_answer["FRIEND"] and "blocks" not in by_answer["PEEK"]
    assert by_answer["CRANE"] == ["definition", "technique", "letter", "reveal"]


def test_practice_skips_seen_clues_then_starts_again(page: Page) -> None:
    assert page.practice([0, 1]).state["practice"] == 2
    assert page.practice(list(range(8))).state["practice"] == 0


def test_an_option_is_explained_by_the_model_and_highlighted(page: Page) -> None:
    page.practice().replies(say("The definition is 'Little glass balls'.")).turn("definition")

    assert page.last["text"] == "The definition is 'Little glass balls'."
    assert not page.last["tentative"]
    assert page.state["highlights"] == {"definition": [0, 1, 2]}
    assert '\\"answer\\":\\"MARBLES\\"' in page.prompt()  # it teaches from the full parse
    assert "Never write the answer" in page.prompt()
    assert page.llm.requests[-1]["tools"] is None  # nothing to look up


def test_a_theory_is_judged_without_naming_hidden_words_beside_it(page: Page) -> None:
    page.practice().replies(say("No.")).turn("message", "is it hidden in glass balls?")

    beside = page.llm.requests[-1]["messages"][-1]["content"]
    assert "Talk only about the clue words and the technique in their message" in beside
    assert not any(word in beside for word in ("muddled", "rambles", "anagram"))


def test_the_state_never_holds_the_answer_before_it_is_out(page: Page) -> None:
    page.practice().replies(say("From the fodder.")).turn("letter")

    assert page.state["cells"] == ["M", "", "", "", "", "", ""]
    assert page.messages[0] == {"kind": "notice", "text": "Letter 1 is M.", "tentative": False}
    assert "MARBLES" not in json.dumps(page.state)


def test_letters_stop_before_the_answer_is_complete(page: Page) -> None:
    page.practice()
    for _ in range(6):
        page.replies(say("Here.")).turn("letter")

    assert page.state["cells"].count("") == 1
    assert "letter" not in page.options


def test_right_guess_finishes_with_a_recap(page: Page) -> None:
    page.practice().replies(say("Rearrange 'rambles' for MARBLES.")).turn("guess", "marbles")

    assert [m["text"] for m in page.messages] == [
        "Yes, MARBLES is right.",
        "Rearrange 'rambles' for MARBLES.",
    ]
    assert page.state["finished"] and "".join(page.state["cells"]) == "MARBLES"
    assert set(page.state["highlights"]) == {"definition", "indicator", "fodder"}
    assert "reveal" not in page.options and "letter" not in page.options


def test_wrong_guess_is_checked_by_code_and_discussed(page: Page) -> None:
    page.practice().replies(say("A fair thought.")).turn("guess", "baubles")

    assert [m["text"] for m in page.messages] == ["It's not BAUBLES.", "A fair thought."]
    assert not page.state["finished"]


def test_guess_of_the_wrong_length_costs_no_tokens(page: Page) -> None:
    page.practice().turn("guess", "ball")

    assert page.last["text"] == "That has 4 letters, and the answer has 7."
    assert page.llm.requests == []


@pytest.mark.parametrize("text", ["marbles", " Marbles?", "MARBLES!"])
def test_the_bare_answer_goes_straight_to_code(page: Page, text: str) -> None:
    page.practice().replies(say("Well done.")).turn("message", text)

    assert page.state["finished"]
    assert len(page.llm.requests) == 1 and page.llm.requests[0]["tools"] is None  # the recap


@pytest.mark.parametrize("text", ["What about marbles?", "could be marbles, since it rhymes"])
def test_the_model_submits_a_guess_it_recognises(page: Page, text: str) -> None:
    page.practice().replies(call("submit_guess", word="Marbles"), say("MARBLES it is.")).turn(
        "message", text
    )

    assert [m["text"] for m in page.messages] == ["Yes, MARBLES is right.", "MARBLES it is."]
    assert page.state["finished"] and "recap" not in page.options
    assert "Recap the full parse" in page.prompt()


def test_a_wrong_guess_in_a_question(page: Page) -> None:
    page.practice().replies(call("submit_guess", word="baubles"), say("BAUBLES has a U.")).turn(
        "message", "What about baubles?"
    )

    assert [m["text"] for m in page.messages] == ["It's not BAUBLES.", "BAUBLES has a U."]
    assert not page.state["finished"]


@pytest.mark.parametrize("text", ["I doubt it's marbles", "is it marbles-ish?", "maybe marbles"])
def test_the_answer_in_a_message_solves_nothing_by_itself(page: Page, text: str) -> None:
    page.practice().replies(say("Is MARBLES your guess?")).turn("message", text)

    assert page.last["text"] == "Is MARBLES your guess?"  # their own word: not a leak
    assert not page.state["finished"] and "reveal" in page.options
    assert "ask whether that is their guess" in page.prompt()
    assert "They have seen the answer" not in page.prompt()


@pytest.mark.parametrize("word", ["marbles", "MARBLES", "rambles"])
def test_the_model_cannot_guess_for_the_user(page: Page, word: str) -> None:
    page.practice().replies(call("submit_guess", word=word), say("Tell me more.")).turn(
        "message", "is it about toys?"
    )

    assert [m["text"] for m in page.messages] == ["Tell me more."]
    assert not page.state["finished"]
    assert (
        "did not type that word" in page.prompt()
        and "right" not in page.llm.requests[-1]["messages"][-1]["content"]
    )


def test_the_model_is_reminded_of_an_answer_they_only_mentioned(page: Page) -> None:
    # Seen live: after "I doubt it's lover", the next reply used LOVER as a fact.
    page.practice().replies(say("Why not?")).turn("message", "I doubt it's marbles")
    page.replies(say("Hm.")).turn("message", "what about muddled?")
    assert "mentioned the right answer earlier" in page.prompt()


def test_an_earlier_message_is_not_a_guess_now(page: Page) -> None:
    page.practice().replies(say("Why not?")).turn("message", "I doubt it's marbles")
    page.replies(call("submit_guess", word="marbles"), say("Go on.")).turn("message", "hmm")
    assert not page.state["finished"]


def test_reveal(page: Page) -> None:
    page.practice().replies(say("Here is how it works.")).turn("reveal")

    assert page.messages[0]["text"] == "The answer is MARBLES."
    assert page.state["finished"]


@pytest.mark.parametrize("text", ["I give up", "tell me the answer please", "What's the answer?"])
def test_reveal_can_be_typed(page: Page, text: str) -> None:
    assert page.practice().replies(say("Recap.")).turn("message", text).state["finished"]


def test_asking_not_to_be_told_does_not_reveal(page: Page) -> None:
    page.practice().replies(say("Of course.")).turn("message", "don't tell me the answer")
    assert not page.state["finished"]


# --- keeping the answer back ---


def test_a_leak_is_reworded(page: Page) -> None:
    page.practice().replies(say("It means MARBLES."), say("Think of toys.")).turn("definition")

    assert page.last["text"] == "Think of toys."
    assert "gives the answer away" in page.prompt()
    assert "MARBLES" not in json.dumps(page.tutor.sessions[page.state["id"]].history)


def test_a_second_leak_gets_the_fallback(page: Page) -> None:
    page.practice().replies(say("MARBLES."), say("M-A-R-B-L-E-S")).turn("definition")
    assert page.last["text"] == FALLBACKS[0]


@pytest.fixture
def buttercup(page: Page) -> Page:
    """Two pieces: BUTTER (goat) and CUP (trophy)."""
    return page.practice([0, 1])


def test_all_the_blocks_at_once_are_a_leak(buttercup: Page) -> None:
    both = "The goat is a butter, and the trophy, of course, is a cup."
    buttercup.replies(say(both), say("A goat butts.")).turn("blocks")
    assert buttercup.last["text"] == "A goat butts."


def test_the_last_block_is_a_leak_after_the_others(buttercup: Page) -> None:
    buttercup.replies(say("The goat gives BUTTER.")).turn("blocks")
    assert buttercup.last["text"] == "The goat gives BUTTER."

    buttercup.replies(say("The trophy gives CUP."), say("What do winners lift?")).turn(
        "message", "and the second block?"
    )
    assert buttercup.last["text"] == "What do winners lift?"


def test_blocks_the_user_found_can_be_confirmed(buttercup: Page) -> None:
    buttercup.replies(say("Yes: a butter, then a cup.")).turn("message", "a butter and a cup")
    assert buttercup.last["text"] == "Yes: a butter, then a cup."


def test_a_piece_printed_in_the_clue_is_no_secret(page: Page) -> None:
    friend = page.practice([0, 1, 2, 3, 4])  # R inside Fiend
    text = "There are two pieces: 'right' is shortened to R, and it goes inside 'Fiend'."
    assert friend.replies(say(text)).turn("blocks").last["text"] == text

    friend.replies(say("F starts 'Fiend'.")).turn("letter")
    second = "R is the usual short form of 'right'."
    assert friend.replies(say(second)).turn("letter").last["text"] == second


def test_the_fallback_does_not_leak_either(page: Page) -> None:
    session = page.tutor.practice()
    assert session.worksheet
    session.started = True
    session.worksheet = session.worksheet.model_copy(update={"answer": "PART"})
    page.state = session.state()
    page.replies(say("PART."), say("PART!")).turn("definition")
    assert page.last["text"] == FALLBACKS[1]


def test_a_failed_rewording_does_not_show_the_leak(page: Page) -> None:
    page.practice().replies(say("MARBLES."), LLMError("down")).turn("definition")
    assert [m["text"] for m in page.messages] == [TROUBLE]


# --- the user's own clue ---


def test_a_proven_clue_gets_the_options(page: Page) -> None:
    page.own("Crime of broken Senator")  # tier 0: code alone

    assert page.state["known"]
    assert "definition" in page.options and "thoughts" not in page.options
    assert "TREASON" not in json.dumps([page.messages, page.state])


def test_an_unproven_clue_offers_thoughts_only(page: Page) -> None:
    unsolved(page)

    assert not page.state["known"]
    assert page.options == ["thoughts", "best_guess"]
    assert "Do you want my thoughts" in page.last["text"]
    assert "TREASON" not in json.dumps([page.messages, page.state])
    for hidden in ("definition", "reveal", "letter"):
        response = page.http.post(f"/api/sessions/{page.state['id']}/turn", json={"action": hidden})
        assert response.status_code == 422


@pytest.mark.parametrize(("action", "text"), [("thoughts", ""), ("message", "Yes please!")])
def test_thoughts_are_marked_as_thoughts(page: Page, action: str, text: str) -> None:
    unsolved(page).replies(
        call("synonyms", phrase="wrongdoing"), say("'arranged' could be the indicator.")
    ).turn(action, text)

    assert page.last["tentative"]
    assert "could be" in page.prompt() and "each part could be" in page.prompt()
    assert "no past clue links" in page.prompt()  # why it wasn't proven
    assert page.options == ["best_guess"]


def test_the_pencilled_answer_is_kept_back_too(page: Page) -> None:
    unsolved(page).replies(say("Could be TREASON."), say("Try rearranging.")).turn("thoughts")
    assert page.last["text"] == "Try rearranging."


def test_thoughts_can_be_asked_for_again_after_the_fallback(page: Page) -> None:
    unsolved(page).replies(say("TREASON."), say("TREASON!")).turn("thoughts")
    assert page.last["text"] == FALLBACKS[0] and "thoughts" in page.options


def test_other_answers_can_be_discussed_when_the_real_one_is_known(page: Page) -> None:
    sheet = practice_clues()[0].worksheet.model_dump() | {"answer": "BAUBLES"}
    page.practice().replies(call("verify_parse", **sheet), say("BAUBLES has a U.")).turn(
        "message", "toys that hang on a tree?"
    )
    assert page.last["text"] == "BAUBLES has a U."


def test_the_users_own_word_can_be_discussed(page: Page) -> None:
    nothing_found(page).replies(
        call("verify_parse", **UNPROVEN), say("TREASON uses every letter.")
    ).turn("message", "What about treason?")

    assert page.last["text"] == "TREASON uses every letter." and not page.state["finished"]


def test_the_user_gets_the_credit_for_their_own_answer(page: Page) -> None:
    nothing_found(page).replies(
        call("submit_guess", word="treason"), call("verify_parse", **UNPROVEN), say("It may be.")
    ).turn("message", "What about treason?")
    page.replies(say("Thoughts.")).turn("guess", "treason")

    assert page.messages[0]["text"] == "TREASON fits, but I can't prove it."


def test_guessing_the_pencilled_answer_is_not_called_right(page: Page) -> None:
    unsolved(page).replies(say("My best thoughts are...")).turn("guess", "treason")

    assert page.messages[0]["text"] == "TREASON fits, and I had it too, but I can't prove it."
    assert page.last["tentative"] and "are thoughts" in page.prompt()


def test_best_guess_is_shown_when_asked_for(page: Page) -> None:
    unsolved(page).replies(say("TREASON could be right.")).turn("best_guess")

    assert "can't prove it" in page.messages[0]["text"]
    assert page.last["text"] == "TREASON could be right."
    assert page.options == []


def test_a_joint_parse_that_verifies_unlocks_the_options(page: Page) -> None:
    session = page.tutor.own_clue("Senator arranged crime", "7")
    session.started = True  # as if the solver had found nothing
    page.state = session.state()
    assert "definition" not in page.options

    page.replies(call("verify_parse", **PROVEN), say("Your idea works. Now rearrange.")).turn(
        "message", "Could arranged mean an anagram of Senator?"
    )

    assert page.messages[-1]["text"] == UNLOCKED
    assert page.state["known"] and "definition" in page.options
    assert "TREASON" not in json.dumps([page.messages, page.state])
    assert "don't say it" in page.prompt()


def test_a_joint_parse_with_the_answer_already_named_finishes(page: Page) -> None:
    session = page.tutor.own_clue("Senator arranged crime", "7")
    session.started = True
    page.state = session.state()
    page.replies(call("verify_parse", **PROVEN), say("TREASON it is.")).turn("guess", "treason")

    assert page.state["finished"] and page.state["known"] and "recap" in page.options
    assert page.messages[0]["text"] == "TREASON it is."


def nothing_found(page: Page, clue: str = "Senator arranged wrongdoing") -> Page:
    """An own clue the solver got nowhere with."""
    session = page.tutor.own_clue(clue, "7")
    session.started = True
    page.state = session.state()
    return page


def test_the_model_keeps_an_answer_it_found_itself(page: Page) -> None:
    nothing_found(page).replies(
        call("verify_parse", **UNPROVEN), say("It could be TREASON."), say("Try rearranging.")
    ).turn("message", "an anagram?")

    assert "Never write the answer" in page.prompt(0)
    assert page.last["text"] == "Try rearranging."
    assert page.options == ["thoughts", "best_guess"]  # now there is one to ask for


def test_every_answer_tried_is_kept_back(page: Page) -> None:
    other = UNPROVEN | {"answer": "ATONERS"}
    unsolved(page).replies(call("verify_parse", **other), say("ATONERS?"), say("Hm.")).turn(
        "message", "an anagram?"
    )
    assert page.last["text"] == "Hm."


def test_a_better_answer_after_the_best_guess_starts_afresh(page: Page) -> None:
    nothing_found(page, "Senator arranged crime")
    session = page.tutor.sessions[page.state["id"]]
    session.worksheet = Worksheet.model_validate(PROVEN | {"answer": "ATONERS"})
    page.replies(say("Perhaps.")).turn("best_guess")
    assert page.state["finished"]

    page.replies(call("verify_parse", **PROVEN), say("I have a better idea.")).turn(
        "message", "are you sure?"
    )
    assert page.state["known"] and not page.state["finished"]
    assert page.state["highlights"] == {}
    assert not session.recapped and "reveal" in page.options
    assert "TREASON" not in json.dumps([page.messages, page.state])


def test_excluded_puzzles_prove_nothing(page: Page) -> None:
    page.tutor.exclude_urls = ["https://times.example/1/"]  # the only "Crime" -> TREASON
    nothing_found(page, "Senator arranged crime").replies(
        call("verify_parse", **PROVEN), call("definition_answers", phrase="crime"), say("Hm.")
    ).turn("message", "an anagram?")

    assert not page.state["known"]
    assert page.llm.requests[-1]["messages"][-1]["content"] == '{"results":[],"total":0}'


def test_an_unproven_parse_unlocks_nothing(page: Page) -> None:
    unsolved(page).replies(call("verify_parse", **UNPROVEN), say("Not proven yet.")).turn(
        "message", "an anagram?"
    )
    assert not page.state["known"] and page.options == ["thoughts", "best_guess"]


# --- when the model misbehaves or is unavailable ---


def test_rate_limit_mid_chat_keeps_the_session(page: Page) -> None:
    page.practice().replies(RateLimitedError("per day")).turn("definition")

    assert page.last == {"kind": "error", "text": OUT_OF_QUOTA, "tentative": False}
    assert page.replies(say("Back again.")).turn("definition").last["text"] == "Back again."


def test_rate_limit_while_solving_can_be_retried(page: Page) -> None:
    page.replies(RateLimitedError("per day")).own()
    assert page.last["text"] == OUT_OF_QUOTA and page.options == ["start"]

    page.replies(say(json.dumps(UNPROVEN)), call("submit_answer", **UNPROVEN)).turn("start")
    assert page.options == ["thoughts", "best_guess"]


def test_reveal_works_without_the_model(page: Page) -> None:
    page.practice().replies(LLMError("down")).turn("reveal")
    assert [m["text"] for m in page.messages] == ["The answer is MARBLES.", TROUBLE]


def test_an_empty_reply_is_retried_once(page: Page) -> None:
    # Seen live: a recap came back empty.
    assert page.practice().replies(say(" "), say("Here.")).turn("fodder").last["text"] == "Here."
    assert page.replies(say(""), InvalidToolCallError("bad")).turn("fodder").last["text"] == TROUBLE


def test_a_recap_that_failed_can_be_asked_for(page: Page) -> None:
    unsolved(page).replies(LLMError("down")).turn("guess", "treason")
    assert page.options == ["recap"]

    assert page.replies(say("My best thoughts...")).turn("recap").last["tentative"]
    assert page.options == [] and "are thoughts" in page.prompt()


def test_tool_rounds_are_capped(page: Page) -> None:
    looping = [call("synonyms", phrase=str(n)) for n in range(MAX_ROUNDS - 1)]
    page.practice().replies(*looping, InvalidToolCallError("bad"), say("Enough.")).turn(
        "message", "is it an anagram?"
    )

    assert page.last["text"] == "Enough."
    assert page.llm.requests[-1]["tools"] is None


def test_history_is_bounded(page: Page) -> None:
    page.practice()
    for n in range(12):
        page.replies(say(f"reply {n}")).turn("message", f"question {n}")

    assert len(page.llm.requests[-1]["messages"]) == 1 + 8 + 2
    assert "question 11" in page.prompt() and "question 5" not in page.prompt()


# --- the web layer ---


@pytest.mark.parametrize(
    "body",
    [
        {"clue": "", "enumeration": "7"},
        {"clue": "x" * 300, "enumeration": "7"},
        {"clue": "Senator arranged crime", "enumeration": ""},
        {"clue": "Senator arranged crime", "enumeration": "seven"},
        {"clue": "Senator arranged crime", "enumeration": "0"},
        {"clue": "Senator arranged crime", "enumeration": "99999"},
        {"clue": "Senator arranged crime", "enumeration": "7", "pattern": "T?E"},
        {"clue": "Senator arranged crime", "enumeration": "7", "pattern": "T?E?S?1"},
    ],
)
def test_bad_clues_are_explained(page: Page, body: dict[str, str]) -> None:
    response = page.http.post("/api/clue", json=body)
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)


def test_a_pasted_clue_may_carry_its_length_and_pattern(page: Page) -> None:
    body = {"clue": "  Senator arranged  crime (7)", "pattern": "t.e_s?n"}
    state = page.http.post("/api/clue", json=body).json()

    assert state["words"] == ["Senator", "arranged", "crime"]
    assert state["cells"] == ["T", "", "E", "", "S", "", "N"]


def test_bad_turns(page: Page) -> None:
    page.practice()
    url = f"/api/sessions/{page.state['id']}/turn"

    assert page.http.post(url, json={"action": "message", "text": "  "}).status_code == 422
    assert page.http.post(url, json={"action": "dance"}).status_code == 422
    assert page.http.post("/api/sessions/nope/turn", json={"action": "start"}).status_code == 404
    with page.tutor.sessions[page.state["id"]].lock:  # a turn is still running
        assert page.http.post(url, json={"action": "reveal"}).status_code == 409


def test_other_hosts_are_refused(page: Page) -> None:
    assert page.http.get("/", headers={"host": "evil.example"}).status_code == 400


def test_the_page_is_served(page: Page) -> None:
    assert "<title>" in page.http.get("/").text


def test_progress_never_names_what_is_tested(page: Page, lexicon: Lexicon) -> None:
    page.practice()
    seen: list[str] = []
    session = page.tutor.sessions[page.state["id"]]
    complete = page.llm.complete

    def watching(*args: Any, **kwargs: Any) -> Completion:
        url = f"/api/sessions/{session.id}/progress"
        seen.append(page.http.get(url).json()["progress"])
        return complete(*args, **kwargs)

    page.tutor.llm = type("Watching", (), {"complete": staticmethod(watching)})()
    page.replies(call("find_anagrams", letters="rambles"), say("Yes.")).turn("message", "anagram?")

    assert seen == ["thinking…", "thinking…"] and session.progress == ""
    assert set(PROGRESS) == {
        *Toolbox(Dictionary([]), lexicon).tools,
        "verify_parse",
        "submit_guess",
    }


def test_the_session_limit_holds_under_load(page: Page) -> None:
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(20) as pool:
            list(pool.map(lambda _: page.tutor.practice(), range(1500)))
    finally:
        sys.setswitchinterval(interval)
    assert len(page.tutor.sessions) == MAX_SESSIONS


def test_the_least_recently_used_session_is_dropped(page: Page) -> None:
    first, second, third = (page.tutor.practice() for _ in range(3))
    page.tutor.turn(first, "start")
    with second.lock:  # a turn is running
        for _ in range(MAX_SESSIONS - 2):
            page.tutor.practice()

    assert first.id in page.tutor.sessions and second.id in page.tutor.sessions
    assert third.id not in page.tutor.sessions and len(page.tutor.sessions) == MAX_SESSIONS
