"""The tutor end to end through its web API, with a scripted model and a tiny lexicon."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Self

import pytest
from fastapi.testclient import TestClient

from cryptic_agent.agent.solver import REPEATED_CALL_NOTE
from cryptic_agent.agent.tools import Toolbox
from cryptic_agent.agent.verify import Verdict
from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.llm.client import (
    Completion,
    InvalidToolCallError,
    LLMError,
    RateLimitedError,
    RequestTooLargeError,
    ScriptedLLM,
    ToolCall,
    Usage,
)
from cryptic_agent.models import normalize_answer
from cryptic_agent.tools.dictionary import Dictionary
from cryptic_agent.tutor.chat import (
    FALLBACKS,
    GREETING,
    MAX_CONVERSATIONS,
    MAX_ROUNDS,
    NO_CLUE_OF_MINE,
    NOT_ALL,
    NOTHING_LEFT,
    OUT_OF_QUOTA,
    PRACTICE_AGAIN,
    PRACTICE_START,
    PROGRESS,
    REOPENED,
    SHALL_I,
    SOLVED_START,
    TROUBLE,
    UNLOCKED,
    Conversation,
    Session,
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


def both(*readings: Completion) -> Completion:
    """A message that wants several things."""
    steps = [step for r in readings for step in json.loads(r.content)["steps"]]
    return Completion(json.dumps({"steps": steps}), [], "read", Usage(100, 20))


def want(want: str, **fields: Any) -> Completion:
    """The first call for a typed message, which reads what it asks for."""
    letters = [{"position": p, "letter": c} for p, c in fields.pop("letters", [])]
    step = {"want": want, "letters": letters} | fields
    return Completion(json.dumps({"steps": [step]}), [], "read", Usage(100, 20))


class Page:
    """What the browser does: open a chat, take turns, keep the latest state."""

    def __init__(self, llm: ScriptedLLM, lexicon_path: Path) -> None:
        self.llm = llm
        self.tutor = Tutor(llm, Dictionary(["treason", "senator", "carpet"]), lexicon_path)
        self.http = TestClient(create_app(self.tutor), base_url="http://127.0.0.1")
        self.messages: list[dict[str, Any]] = []
        self.see(self.http.post("/api/conversations", json={}).json())

    def see(self, response: dict[str, Any]) -> None:
        """`state` is the open clue's, with the conversation's id and options."""
        self.messages, state = response["messages"], response["state"]
        self.clue = state["clue"]
        self.state: dict[str, Any] = state | (self.clue or {})

    @property
    def chat(self) -> Conversation:
        return self.tutor.conversations[self.state["id"]]

    @property
    def session(self) -> Session:
        assert self.chat.session
        return self.chat.session

    @property
    def url(self) -> str:
        return f"/api/conversations/{self.state['id']}"

    def practice(self, *, number: int | None = None) -> Self:
        """The next practice clue, or a certain one, without spending a model call on it."""
        if number is None:
            self.tutor.practice(self.chat)
        else:
            clue = practice_clues()[number]
            self.tutor._open(
                self.chat,
                Session(clue.clue, clue.enumeration, practice=number, worksheet=clue.worksheet,
                        known=True, started=True, made_by="builtin"),
            )  # fmt: skip
        return self.look()

    def look(self) -> Self:
        self.see({"messages": self.messages, "state": self.chat.state()})
        return self

    def own(self, clue: str = "Senator arranged wrongdoing", length: str = "7") -> Self:
        self.llm.replies.insert(0, want("own_clue", clue=clue, length=length))
        return self.say(f"{clue} ({length})")

    def say(self, text: str) -> Self:
        """Type a message. Unless the test says how it is read, it is just talk."""
        first = self.llm.replies[0] if self.llm.replies else None
        bare = self.chat.session is not None and normalize_answer(text) == self.session.answer
        if not bare and not (isinstance(first, Completion) and first.finish_reason == "read"):
            self.llm.replies.insert(0, want("talk"))
        return self.turn("message", text)

    def guess(self, word: str) -> Self:
        """Type a guess. Only the answer itself needs no model to recognise it."""
        if word.upper() != self.session.answer:
            self.llm.replies.insert(0, want("submit_guess", word=word))
        return self.say(word)

    def turn(self, action: str, text: str = "") -> Self:
        response = self.http.post(f"{self.url}/turn", json=self.sends(action, text))
        assert response.status_code == 200, response.text
        self.see(response.json())
        return self

    def sends(self, action: str, text: str = "") -> dict[str, Any]:
        """What the page posts: it names the clue it is showing."""
        session = self.clue["session"] if self.clue else None
        return {"action": action, "text": text, "session": session}

    def replies(self, *replies: Completion | Exception) -> Self:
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
        by_answer[clue.worksheet.answer] = page.practice(number=i).options

    assert "blocks" in by_answer["BUTTERCUP"] and "indicator" not in by_answer["BUTTERCUP"]
    assert "blocks" in by_answer["FRIEND"] and "blocks" not in by_answer["PEEK"]
    assert by_answer["CRANE"] == ["definition", "technique", "letter", "reveal"]


def test_practice_skips_seen_clues_then_starts_again(page: Page) -> None:
    offered = [page.practice().state["practice"] for _ in range(10)]
    assert offered == [*range(8), 0, 1]


def test_an_option_is_explained_by_the_model_and_highlighted(page: Page) -> None:
    page.practice().replies(say("The definition is 'Little glass balls'.")).turn("definition")

    assert page.last["text"] == "The definition is 'Little glass balls'."
    assert not page.last["tentative"]
    assert page.state["highlights"] == {"definition": [0, 1, 2]}
    assert '\\"answer\\":\\"MARBLES\\"' in page.prompt()  # it teaches from the full parse
    assert "Never write the answer" in page.prompt()
    assert page.llm.requests[-1]["tools"] is None  # nothing to look up


def test_a_theory_is_judged_without_naming_hidden_words_beside_it(page: Page) -> None:
    page.practice().replies(say("No.")).say("is it hidden in glass balls?")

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
    page.practice().replies(say("Rearrange 'rambles' for MARBLES.")).guess("marbles")

    assert [m["text"] for m in page.messages] == [
        "Yes, MARBLES is right.",
        "Rearrange 'rambles' for MARBLES.",
    ]
    assert page.state["finished"] and "".join(page.state["cells"]) == "MARBLES"
    assert set(page.state["highlights"]) == {"definition", "indicator", "fodder"}
    assert "reveal" not in page.options and "letter" not in page.options


def test_wrong_guess_is_checked_by_code_and_discussed(page: Page) -> None:
    page.practice().replies(say("A fair thought.")).guess("baubles")

    assert [m["text"] for m in page.messages] == ["It's not BAUBLES.", "A fair thought."]
    assert not page.state["finished"]


def test_guess_of_the_wrong_length_is_counted_by_code(page: Page) -> None:
    page.practice().replies(say("Count the squares.")).guess("ball")

    assert page.messages[0]["text"] == "That has 4 letters, and the answer has 7."


@pytest.mark.parametrize("text", ["marbles", " Marbles?", "MARBLES!"])
def test_the_bare_answer_goes_straight_to_code(page: Page, text: str) -> None:
    page.practice().replies(say("Well done.")).say(text)

    assert page.state["finished"]
    assert len(page.llm.requests) == 1 and page.llm.requests[0]["tools"] is None  # the recap


@pytest.mark.parametrize("text", ["What about marbles?", "could be marbles, since it rhymes"])
def test_the_model_submits_a_guess_it_recognises(page: Page, text: str) -> None:
    page.practice().replies(want("submit_guess", word="Marbles"), say("MARBLES it is.")).say(text)

    assert [m["text"] for m in page.messages] == ["Yes, MARBLES is right.", "MARBLES it is."]
    assert page.state["finished"] and "recap" not in page.options
    assert "Recap the full parse" in page.prompt()


def test_a_wrong_guess_in_a_question(page: Page) -> None:
    page.practice().replies(want("submit_guess", word="baubles"), say("BAUBLES has a U.")).say(
        "What about baubles?"
    )

    assert [m["text"] for m in page.messages] == ["It's not BAUBLES.", "BAUBLES has a U."]
    assert not page.state["finished"]


@pytest.mark.parametrize("text", ["I doubt it's marbles", "is it marbles-ish?", "maybe marbles"])
def test_the_answer_in_a_message_solves_nothing_by_itself(page: Page, text: str) -> None:
    page.practice().replies(say("Is MARBLES your guess?")).say(text)

    assert page.last["text"] == "Is MARBLES your guess?"  # their own word: not a leak
    assert not page.state["finished"] and "reveal" in page.options
    assert "ask whether that is their guess" in page.prompt()
    assert "They have seen the answer" not in page.prompt()


@pytest.mark.parametrize("word", ["marbles", "MARBLES", "rambles"])
def test_the_model_cannot_guess_for_the_user(page: Page, word: str) -> None:
    page.practice().replies(want("submit_guess", word=word), say("Tell me more.")).say(
        "is it about toys?"
    )

    assert [m["text"] for m in page.messages] == ["Tell me more."]
    assert not page.state["finished"]
    assert "right answer is not in their message" in page.prompt()


def test_the_model_is_reminded_of_an_answer_they_only_mentioned(page: Page) -> None:
    # Seen live: after "I doubt it's lover", the next reply used LOVER as a fact.
    page.practice().replies(say("Why not?")).say("I doubt it's marbles")
    page.replies(say("Hm.")).say("what about muddled?")
    assert "mentioned the right answer earlier" in page.prompt()


def test_an_earlier_message_is_not_a_guess_now(page: Page) -> None:
    page.practice().replies(say("Why not?")).say("I doubt it's marbles")
    page.replies(want("submit_guess", word="marbles"), say("Go on.")).say("hmm")
    assert not page.state["finished"]


def test_reveal(page: Page) -> None:
    page.practice().replies(say("Here is how it works.")).turn("reveal")

    assert page.messages[0]["text"] == "The answer is MARBLES."
    assert page.state["finished"]


@pytest.mark.parametrize("text", ["I give up", "tell me the answer please", "What's the answer?"])
def test_reveal_can_be_typed(page: Page, text: str) -> None:
    page.practice().replies(want("show_part", part="reveal")).say(text)
    assert [m["text"] for m in page.messages] == [SHALL_I] and not page.state["finished"]
    assert page.options[0] == "reveal"  # the button is at hand
    page.replies(want("show_part", part="reveal"), say("So it's MARBLES.")).say("yes")

    assert [m["text"] for m in page.messages] == ["The answer is MARBLES.", "So it's MARBLES."]
    assert page.state["finished"] and "recap" not in page.options and page.session.revealed


def test_only_an_answer_to_the_question_reveals(page: Page) -> None:
    reveal = want("show_part", part="reveal")
    page.practice().replies(reveal).say("please don't reveal it, I'm just stuck")
    page.replies(say("Look at the end.")).say("no, a nudge")
    assert page.options[0] == "definition"
    page.replies(reveal).say("ok yes")  # the question was two messages ago
    assert page.last["text"] == SHALL_I and not page.state["finished"]
    page.replies(say("So it's MARBLES.")).turn("reveal")  # a tap needs no question
    assert page.state["finished"]


def test_a_typed_best_guess_is_asked_about_too(page: Page) -> None:
    ask = want("show_part", part="best_guess")
    unsolved(page).replies(ask).say("just tell me")
    assert page.last["text"] == SHALL_I and page.options[0] == "best_guess"
    page.replies(ask, say("Perhaps an anagram.")).say("yes")
    assert "TREASON" in page.messages[0]["text"] and page.state["finished"]


@pytest.mark.parametrize(("word", "right"), [("marbles", True), ("baubles", False)])
def test_a_guess_or_else_the_answer(page: Page, word: str, right: bool) -> None:
    both_wants = both(want("submit_guess", word=word), want("show_part", part="reveal"))
    page.practice().replies(both_wants, say("About that.")).say(f"is it {word}? if not reveal it")

    assert "couldn't be done" not in page.prompt() and page.state["finished"] == right
    assert (page.last["text"] == SHALL_I) != right


def test_asking_not_to_be_told_does_not_reveal(page: Page) -> None:
    page.practice().replies(say("Of course.")).say("don't tell me the answer")
    assert not page.state["finished"]


# --- keeping the answer back ---


def test_a_leak_is_reworded(page: Page) -> None:
    page.practice().replies(say("It means MARBLES."), say("Think of toys.")).turn("definition")

    assert page.last["text"] == "Think of toys."
    assert "gives the answer away" in page.prompt()
    assert "MARBLES" not in json.dumps(page.chat.history)


def test_a_second_leak_gets_the_fallback(page: Page) -> None:
    page.practice().replies(say("MARBLES."), say("M-A-R-B-L-E-S")).turn("definition")
    assert page.last["text"] == FALLBACKS[0]


@pytest.fixture
def buttercup(page: Page) -> Page:
    """Two pieces: BUTTER (goat) and CUP (trophy)."""
    return page.practice(number=2)


def test_all_the_blocks_at_once_are_a_leak(buttercup: Page) -> None:
    both = "The goat is a butter, and the trophy, of course, is a cup."
    buttercup.replies(say(both), say("A goat butts.")).turn("blocks")
    assert buttercup.last["text"] == "A goat butts."


def test_the_last_block_is_a_leak_after_the_others(buttercup: Page) -> None:
    buttercup.replies(say("The goat gives BUTTER.")).turn("blocks")
    assert buttercup.last["text"] == "The goat gives BUTTER."

    buttercup.replies(say("The trophy gives CUP."), say("What do winners lift?")).say(
        "and the second block?"
    )
    assert buttercup.last["text"] == "What do winners lift?"


def test_blocks_the_user_found_can_be_confirmed(buttercup: Page) -> None:
    buttercup.replies(say("Yes: a butter, then a cup.")).say("a butter and a cup")
    assert buttercup.last["text"] == "Yes: a butter, then a cup."


def test_a_piece_printed_in_the_clue_is_no_secret(page: Page) -> None:
    friend = page.practice(number=5)  # R inside Fiend
    text = "There are two pieces: 'right' is shortened to R, and it goes inside 'Fiend'."
    assert friend.replies(say(text)).turn("blocks").last["text"] == text

    friend.replies(say("F starts 'Fiend'.")).turn("letter")
    second = "R is the usual short form of 'right'."
    assert friend.replies(say(second)).turn("letter").last["text"] == second


def test_the_fallback_does_not_leak_either(page: Page) -> None:
    session = page.practice().session
    assert session.worksheet
    session.worksheet = session.worksheet.model_copy(update={"answer": "PART"})
    page.replies(say("PART."), say("PART!")).turn("definition")
    assert page.last["text"] == FALLBACKS[1]


def test_a_failed_rewording_does_not_show_the_leak(page: Page) -> None:
    page.practice().replies(say("MARBLES."), LLMError("down")).turn("definition")
    assert [m["text"] for m in page.messages] == [TROUBLE]


def cloud(page: Page, clue: str = "Haze losing carbon is noisy", left: str = "LOUD") -> Page:
    """CLOUD: without C it is LOUD, which code proved. LOUD all but gives CLOUD away."""
    step = {"mechanism": "deletion", "indicator": "losing", "fodder": "carbon noisy",
            "produces": "CLOUD", "explanation": ""}  # fmt: skip
    haze = [{"text": "Haze", "position": "start"}]
    sheet = Worksheet.model_validate(
        PROVEN | {"answer": "CLOUD", "definitions": haze, "wordplay": [step], "link_words": ["is"]}
    )
    verdict = Verdict(answer="CLOUD", status="confirmed", checks=[], remainders=(left,))
    page.tutor._open(
        page.chat, Session(clue, "5", worksheet=sheet, verdict=verdict, known=True, started=True)
    )
    return page.look()


@pytest.mark.parametrize("told", ["Noisy here is loud.", "It leaves L-O-U-D.", "That's LOUDER."])
def test_what_is_left_of_the_answer_is_a_leak(page: Page, told: str) -> None:
    cloud(page).replies(say(told), say("Take a letter off.")).turn("fodder")

    assert page.last["text"] == "Take a letter off."
    assert "what is left once letters come off" in page.prompt()


def test_a_second_naming_of_what_is_left_gets_the_fallback(page: Page) -> None:
    cloud(page, left="PART").replies(say("A part."), say("PART")).turn("fodder")
    assert page.last["text"] == FALLBACKS[1]  # the first has "part" in it


def test_what_is_left_can_be_said_once_they_typed_it(page: Page) -> None:
    cloud(page).replies(say("Yes: noisy is loud.")).say("is noisy loud?")
    assert page.last["text"] == "Yes: noisy is loud."

    page.replies(say("So loud needs a C: CLOUD."), say("Now add the carbon.")).say("then what?")
    assert page.last["text"] == "Now add the carbon."  # the answer is still a secret


def test_what_is_left_can_be_said_once_they_typed_the_answer(page: Page) -> None:
    text = "Then what would be left is LOUD."
    cloud(page).replies(say(text)).say("why might it be cloud?")
    assert not page.state["finished"]  # they only asked
    assert page.last["text"] == text


def test_one_letter_left_over_is_a_fair_hint(page: Page) -> None:
    cloud(page, left="I").replies(say("I would look at the end.")).turn("fodder")
    assert page.last["text"] == "I would look at the end."


def test_what_is_left_can_be_said_once_the_answer_is_out(page: Page) -> None:
    text = "CLOUD without C is LOUD."
    assert cloud(page).replies(say(text)).guess("cloud").last["text"] == text

    assert cloud(page).replies(say(text)).turn("reveal").last["text"] == text
    assert not page.session.typed("CLOUD")


def test_what_is_left_is_no_secret_if_the_clue_prints_it(page: Page) -> None:
    cloud(page, clue="Haze losing carbon is loud").replies(say("'Loud' says it.")).turn("fodder")
    assert page.last["text"] == "'Loud' says it."


def test_a_small_word_left_over_counts_only_when_it_stands_out(page: Page) -> None:
    cloud(page, left="ARE").replies(say("There are three parts.")).turn("fodder")
    assert page.last["text"] == "There are three parts."

    for told in ("It leaves ARE.", "It leaves 'are'.", "It leaves A-R-E."):
        page.replies(say(told), say("Think again.")).say("what is left?")
        assert page.last["text"] == "Think again."


def test_an_unproven_parse_keeps_only_the_answer_back(page: Page) -> None:
    cloud(page).session.known = False
    page.replies(say("Perhaps noisy is loud.")).say("what is noisy?")
    assert page.last["text"] == "Perhaps noisy is loud."


def test_a_clue_they_left_stays_secret_when_its_remainder_is_an_answer(page: Page) -> None:
    left = cloud(page).session
    page.practice()
    worksheet = page.session.worksheet
    assert worksheet
    page.session.worksheet = worksheet.model_copy(update={"answer": "LOUD"})
    page.session.finish()

    assert page.chat.unsolved() == [left]
    assert not page.chat.gives_away("The answer was LOUD.")
    assert page.chat.gives_away("The other was CLOUD.")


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
        response = page.http.post(f"{page.url}/turn", json=page.sends(hidden))
        assert response.status_code == 422


@pytest.mark.parametrize(("action", "text"), [("thoughts", ""), ("message", "Yes please!")])
def test_thoughts_are_marked_as_thoughts(page: Page, action: str, text: str) -> None:
    unsolved(page)
    if text:
        page.replies(want("show_part", part="thoughts"))
    page.replies(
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
    page.practice().replies(call("verify_parse", **sheet), say("BAUBLES has a U.")).say(
        "toys that hang on a tree?"
    )
    assert page.last["text"] == "BAUBLES has a U."


def test_the_users_own_word_can_be_discussed(page: Page) -> None:
    nothing_found(page).replies(
        call("verify_parse", **UNPROVEN), say("TREASON uses every letter.")
    ).say("What about treason?")

    assert page.last["text"] == "TREASON uses every letter." and not page.state["finished"]


def test_the_user_gets_the_credit_for_their_own_answer(page: Page) -> None:
    nothing_found(page).replies(
        want("submit_guess", word="treason"), call("verify_parse", **UNPROVEN), say("It may be.")
    ).say("What about treason?")
    page.replies(say("Thoughts.")).guess("treason")

    assert page.messages[0]["text"] == "TREASON fits, but I can't prove it."


def test_guessing_the_pencilled_answer_is_not_called_right(page: Page) -> None:
    unsolved(page).replies(say("My best thoughts are...")).guess("treason")

    assert page.messages[0]["text"] == "TREASON fits, and I had it too, but I can't prove it."
    assert page.last["tentative"] and "are thoughts" in page.prompt()


def test_best_guess_is_shown_when_asked_for(page: Page) -> None:
    unsolved(page).replies(say("TREASON could be right.")).turn("best_guess")

    assert "can't prove it" in page.messages[0]["text"]
    assert page.last["text"] == "TREASON could be right."
    assert page.options == ["practice"]


def test_a_joint_parse_that_verifies_unlocks_the_options(page: Page) -> None:
    nothing_found(page, "Senator arranged crime")
    assert "definition" not in page.options

    page.replies(call("verify_parse", **PROVEN), say("Your idea works. Now rearrange.")).say(
        "Could arranged mean an anagram of Senator?"
    )

    assert page.messages[-1]["text"] == UNLOCKED
    assert page.state["known"] and "definition" in page.options
    assert "TREASON" not in json.dumps([page.messages, page.state])
    assert "don't say it" in page.prompt()


def test_a_joint_parse_with_the_answer_already_named_finishes(page: Page) -> None:
    nothing_found(page, "Senator arranged crime")
    page.replies(call("verify_parse", **PROVEN), say("TREASON it is.")).guess("treason")

    assert page.state["finished"] and page.state["known"] and "recap" in page.options
    assert page.messages[0]["text"] == "TREASON it is."


def nothing_found(page: Page, clue: str = "Senator arranged wrongdoing") -> Page:
    """An own clue the solver got nowhere with."""
    page.tutor._open(page.chat, Session(clue, "7", started=True))
    return page.look()


def test_the_model_keeps_an_answer_it_found_itself(page: Page) -> None:
    nothing_found(page).replies(
        call("verify_parse", **UNPROVEN), say("It could be TREASON."), say("Try rearranging.")
    ).say("an anagram?")

    assert "Never write the answer" in page.prompt(1)
    assert page.last["text"] == "Try rearranging."
    assert page.options == ["thoughts", "best_guess"]  # now there is one to ask for


def test_every_answer_tried_is_kept_back(page: Page) -> None:
    other = UNPROVEN | {"answer": "ATONERS"}
    unsolved(page).replies(call("verify_parse", **other), say("ATONERS?"), say("Hm.")).say(
        "an anagram?"
    )
    assert page.last["text"] == "Hm."


def test_a_better_answer_after_the_best_guess_starts_afresh(page: Page) -> None:
    nothing_found(page, "Senator arranged crime")
    session = page.session
    session.worksheet = Worksheet.model_validate(PROVEN | {"answer": "ATONERS"})
    page.replies(say("Perhaps.")).turn("best_guess")
    assert page.state["finished"]

    page.replies(call("verify_parse", **PROVEN), say("I have a better idea.")).say("are you sure?")
    assert page.state["known"] and not page.state["finished"]
    assert page.state["highlights"] == {}
    assert not session.recapped and "reveal" in page.options
    assert "TREASON" not in json.dumps([page.messages, page.state])


def test_excluded_puzzles_prove_nothing(page: Page) -> None:
    page.tutor.exclude_urls = ["https://times.example/1/"]  # the only "Crime" -> TREASON
    nothing_found(page, "Senator arranged crime").replies(
        call("verify_parse", **PROVEN), call("definition_answers", phrase="crime"), say("Hm.")
    ).say("an anagram?")

    assert not page.state["known"]
    assert page.llm.requests[-1]["messages"][-1]["content"] == '{"results":[],"total":0}'


def test_an_unproven_parse_unlocks_nothing(page: Page) -> None:
    unsolved(page).replies(call("verify_parse", **UNPROVEN), say("Not proven yet.")).say(
        "an anagram?"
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
    assert page.state["words"] == ["Senator", "arranged", "wrongdoing"]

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
    unsolved(page).replies(LLMError("down")).guess("treason")
    assert page.options == ["practice", "recap"]

    assert page.replies(say("My best thoughts...")).turn("recap").last["tentative"]
    assert page.options == ["practice"] and "are thoughts" in page.prompt()


def test_tool_rounds_are_capped(page: Page) -> None:
    looping = [call("synonyms", phrase=str(n)) for n in range(MAX_ROUNDS - 1)]
    page.practice().replies(*looping, InvalidToolCallError("bad"), say("Enough.")).say(
        "is it an anagram?"
    )

    assert page.last["text"] == "Enough."
    assert page.llm.requests[-1]["tools"] is None
    assert sum(bool(r["tools"]) for r in page.llm.requests) == 8
    assert "at most 8 rounds" in page.prompt()


def test_a_request_that_grew_too_large_ends_the_lookups(page: Page) -> None:
    page.practice().replies(call("synonyms", phrase="crime"), RequestTooLargeError("413"))
    page.replies(say("Enough.")).say("could it be crime?")
    assert page.last == {"kind": "tutor", "text": "Enough.", "tentative": False}
    assert page.llm.requests[-1]["tools"] is None


def tool_results(page: Page) -> list[dict[str, Any]]:
    """What came back from the tools in the latest turn."""
    messages = page.llm.requests[-1]["messages"]
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool"]


def test_the_same_lookup_is_not_run_twice_in_a_turn(page: Page) -> None:
    lookup, other = call("synonyms", phrase="crime"), call("synonyms", phrase="toys")
    page.practice().replies(lookup, other, lookup, say("Hm.")).say("could it be crime?")
    first, second, third = tool_results(page)
    assert "note" not in first and "note" not in second
    assert third == {"note": REPEATED_CALL_NOTE}

    page.replies(lookup, say("Hm.")).say("and now?")  # a new turn starts afresh
    assert "note" not in tool_results(page)[0]


def test_a_parse_can_be_checked_again_once_something_changed(page: Page) -> None:
    parse = call("verify_parse", **UNPROVEN)
    other = call("verify_parse", **json.loads(json.dumps(UNPROVEN).replace("TREASON", "SENATOR")))
    unsolved(page).replies(parse, parse, other, parse, say("Hm.")).say("an anagram?")
    ran = ["status" in result for result in tool_results(page)]
    assert ran == [True, False, True, True]


def test_history_is_bounded(page: Page) -> None:
    page.practice()
    for n in range(12):
        page.replies(say(f"reply {n}")).say(f"question {n}")

    assert len(page.llm.requests[-1]["messages"]) == 1 + 8 + 2
    assert "question 11" in page.prompt() and "question 5" not in page.prompt()


# --- the web layer ---


def test_bad_turns(page: Page) -> None:
    page.practice()
    url = f"{page.url}/turn"

    assert page.http.post(url, json=page.sends("message", "  ")).status_code == 422
    assert page.http.post(url, json=page.sends("dance")).status_code == 422
    assert page.http.post(url, json=page.sends("practice")).status_code == 422  # one is open
    nope = "/api/conversations/nope/turn"
    assert page.http.post(nope, json={"action": "practice"}).status_code == 404
    with page.chat.lock:  # a turn is still running
        assert page.http.post(url, json={"action": "reveal"}).status_code == 409


@pytest.mark.parametrize("action", ["reveal", "message"])
def test_a_page_showing_an_old_clue_is_brought_up_to_date(page: Page, action: str) -> None:
    stale = page.turn("practice").sends(action, "is it a fruit?")
    page.replies(want("practice_clue")).say("another one")  # in another tab

    response = page.http.post(f"{page.url}/turn", json=stale)
    assert response.status_code == 409 and "moved on" in response.json()["detail"]
    assert response.json()["state"]["clue"]["words"][0] == "Stale"
    assert not page.session.finished and page.session.said == []


def test_other_hosts_are_refused(page: Page) -> None:
    assert page.http.get("/", headers={"host": "evil.example"}).status_code == 400


def test_the_page_is_served(page: Page) -> None:
    assert "<title>" in page.http.get("/").text


def test_progress_never_names_what_is_tested(page: Page, lexicon: Lexicon) -> None:
    page.practice()
    seen: list[str] = []
    chat = page.chat
    complete = page.llm.complete

    def watching(*args: Any, **kwargs: Any) -> Completion:
        url = f"{page.url}/progress"
        seen.append(page.http.get(url).json()["progress"])
        return complete(*args, **kwargs)

    page.tutor.llm = type("Watching", (), {"complete": staticmethod(watching)})()
    page.replies(call("find_anagrams", letters="rambles"), say("Yes.")).say("anagram?")

    assert seen == ["thinking…"] * 3 and chat.progress == ""
    assert set(PROGRESS) == {
        *Toolbox(Dictionary([]), lexicon).tools,
        "verify_parse",
    }


def test_the_conversation_limit_holds_under_load(page: Page) -> None:
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(20) as pool:
            list(pool.map(lambda _: page.tutor.open(), range(1500)))
    finally:
        sys.setswitchinterval(interval)
    assert len(page.tutor.conversations) == MAX_CONVERSATIONS


def test_the_least_recently_used_conversation_is_dropped(page: Page) -> None:
    page.tutor.conversations.clear()
    first, second, third = (page.tutor.open()[0] for _ in range(3))
    page.tutor.turn(first, "practice")
    with second.lock:  # a turn is running
        for _ in range(MAX_CONVERSATIONS - 2):
            page.tutor.open()

    assert first.id in page.tutor.conversations and second.id in page.tutor.conversations
    assert third.id not in page.tutor.conversations
    assert len(page.tutor.conversations) == MAX_CONVERSATIONS


# --- one conversation, many clues ---

INVENTED = "Here's another: Quietly hide a fruit in a messy garden (6)"  # seen live


def offered(page: Page, field: str = "want") -> list[str]:
    """The choices the model had when it read the last message."""
    schema = [r["json_schema"] for r in page.llm.requests if r["json_schema"]][-1]
    return list(schema["properties"]["steps"]["items"]["properties"][field]["enum"])


def test_the_page_opens_with_a_greeting_and_no_clue(page: Page) -> None:
    assert [m["text"] for m in page.messages] == [GREETING]
    assert page.clue is None and page.options == ["practice"]

    page.replies(say("An anagram mixes letters up.")).say("what is an anagram?")
    assert page.last["text"] == "An anagram mixes letters up." and not page.last["tentative"]
    assert offered(page) == ["practice_clue", "own_clue", "progress", "talk"]
    assert page.llm.requests[-1]["tools"] is None  # no clue to look anything up for


def test_a_clue_can_be_tapped_or_asked_for(page: Page) -> None:
    page.turn("practice")
    assert page.state["practice"] == 0 and page.llm.requests == []

    page.replies(want("practice_clue")).say("another one!")
    assert page.state["practice"] == 1  # in the same turn
    # Code introduces it. Seen live: left to the model, the words were about an invented clue.
    assert page.last["text"] == PRACTICE_AGAIN and len(page.llm.requests) == 1
    page.replies(say("Which end?")).say("hm")
    assert "LEMON" in page.prompt() and "MARBLES" not in page.prompt()


def test_after_a_solved_clue_another_is_suggested(page: Page) -> None:
    page.turn("practice").replies(say("Well done.")).guess("marbles")
    assert page.state["options"][0] == {"id": "practice", "label": "Another clue"}
    assert page.turn("practice").state["words"][0] == "Stale" and not page.state["finished"]


def test_the_model_cannot_supply_a_practice_clue(page: Page) -> None:
    ask = want("practice_clue", clue="Quietly hide a fruit in a messy garden", length="6")
    page.practice().replies(ask).say("another one!")
    assert page.state["words"][0] == "Stale" and page.last["text"] == PRACTICE_AGAIN


def test_an_invented_clue_is_reworded_then_replaced(page: Page) -> None:
    page.practice().replies(say(INVENTED), say("Shall I find you one?")).say("another one!")
    assert (
        page.last["text"] == "Shall I find you one?" and "a clue that isn't open" in page.prompt()
    )

    page.replies(say(INVENTED), say("“Hidden fruit in the garden (6)”")).say("go on")
    assert page.last["text"] == NO_CLUE_OF_MINE
    assert page.state["practice"] == 0 and "Quietly" not in json.dumps(page.chat.history)


@pytest.mark.parametrize(
    ("text", "invented"),
    [
        (INVENTED, True),
        ("Try this.\nQuietly hide a fruit in a messy garden\n(6)", True),
        ('Try "Quietly hide a fruit in a messy garden (3,3)". Ready?', True),
        ("**Quietly hide a fruit (6 letters)**", True),
        ("Fruit in the garden (6)", True),  # the user typing "fruit" doesn't make it theirs
        ("The clue is: Little glass balls from muddled rambles (7)", False),
        ("Yours was Quiet fruit upset (5).", False),
        ("Look at 'rambles' (7).", False),
        ("There are seven letters (or 7) in it.", False),
        ("Another of mine is Stale monkfish hiding yellow fruit (5)", False),
        ("The fodder has seven letters (7).", False),
        ("Count them: 7 letters in all (7).", False),
        ("Seven letters: Quietly hide a fruit in a messy garden (7)", True),
        ("QUIETLY HIDE A FRUIT IN A MESSY GARDEN (6)", True),
        ("Hide six letters (4)", True),
    ],
)
def test_which_replies_make_up_a_clue(page: Page, text: str, invented: bool) -> None:
    page.practice().replies(say("Hm."), say("Hm.")).say("fruit").say("Yours was Quiet fruit upset")
    assert bool(page.tutor._problem(page.chat, text)) == invented


@pytest.mark.parametrize("answer", ["MARBLES", "marbles", "'marbles'", '"MARBLES"'])
def test_a_recap_can_give_the_length(page: Page, answer: str) -> None:
    recap = f"Mixing 'rambles' gives {answer} (7)."
    page.practice().replies(say(recap)).guess("marbles")
    assert page.last["text"] == recap


def test_a_kind_of_clue_can_be_asked_for(page: Page) -> None:
    ask = want("practice_clue", technique="container")
    page.practice().replies(ask).say("something harder on containers")
    assert page.session.answer == "FRIEND"

    page.replies(ask, say("No more of those.")).say("another container")  # not the open one
    assert page.session.answer == "FRIEND"
    assert "no practice clue of this kind" in page.prompt()
    assert "other" not in offered(page, "technique")


def test_no_practice_clues_left(page: Page) -> None:
    for number in range(8):
        page.practice(number=number).session.finished = True
    page.look()
    assert page.turn("practice").last == {"kind": "tutor", "text": NOTHING_LEFT, "tentative": False}

    page.replies(want("practice_clue"), say("None left.")).say("another")
    assert "every practice clue" in page.prompt() and page.last["text"] == "None left."


def test_one_change_of_clue_per_turn(page: Page) -> None:
    twice = both(want("practice_clue"), want("practice_clue"))
    page.replies(twice).say("a clue")
    assert page.state["practice"] == 0 and page.chat.past == []


@pytest.mark.parametrize("reading", [say("not json"), say('{"steps":[{"want":"dance"}]}')])
def test_a_message_that_cannot_be_read_is_just_talk(page: Page, reading: Completion) -> None:
    broken = Completion(reading.content, [], "read", Usage())
    page.practice().replies(broken, say("Go on.")).say("another one!")
    assert page.last["text"] == "Go on." and page.state["practice"] == 0


# --- the user's own clue, typed in one message ---


@pytest.mark.parametrize(
    ("text", "arguments", "cells"),
    [
        (
            "Senator arranged crime, 7 letters, starts with T and the 5th is S",
            {
                "length": "7",
                "letters": [(1, "T"), (5, "s")],
            },
            "T   S  ",
        ),
        (
            "Senator arranged crime (7) T???S??",
            {"length": "(7)", "pattern": "T???S??"},
            "T   S  ",
        ),
        ("senator arranged crime. seven letters", {"length": "7"}, " " * 7),
        ("12 across: Senator, arranged crime t.._s.n", {"length": "7", "pattern": "t.._s.n"},
         "T   S N"),
        ("It ends in N: “Senator arranged crime” (7)",
         {"length": "7", "letters": [(-1, "N")]}, "      N"),
        ("Senator arranged crime (3,4)", {"length": "3,4"}, " " * 7),
        ("Senator arranged crime, 7 letters", {"length": "7 letters"}, " " * 7),
        ("Senator arranged crime, 3 4", {"length": "3 4"}, " " * 7),
        ("Senator arranged crime, seven", {"length": "seven"}, " " * 7),
        ("Senator arranged crime, sixteen letters", {"length": "16"}, " " * 16),
        ("Senator arranged crime, twenty-one letters", {"length": "21"}, " " * 21),
        ("Senator arranged crime T-E-S-N", {"length": "7", "pattern": "T-E-S-N"}, "T E S N"),
        ("Senator arranged crime (3,3) T?E-S?N", {"length": "3,3", "pattern": "T?E-S?N"},
         "T ES N"),
    ],
)  # fmt: skip
def test_an_own_clue_is_typed_in_one_message(
    page: Page, text: str, arguments: dict[str, Any], cells: str
) -> None:
    page.replies(want("own_clue", clue="Senator arranged crime", **arguments))
    page.replies(*[LLMError("not solved here")]).say(text)

    assert page.state["words"] == ["Senator", "arranged", "crime"]
    assert "".join(c or " " for c in page.state["cells"]) == cells


@pytest.mark.parametrize(
    ("text", "arguments", "problem"),
    [
        ("Senator arranged crime", {}, "haven't said how long"),
        ("Senator arranged crime", {"length": "7"}, "haven't said how long"),
        ("Senator arranged crime, 5th is S", {"length": "5"}, "haven't said how long"),
        ("Senator arranged crime, S as letter 5", {"length": "5"}, "haven't said how long"),
        ("Senator arranged crime, 5 is S", {"length": "5"}, "haven't said how long"),
        ("Senator arranged crime, 7 letters",
         {"length": "7", "clue": "Senator broke"}, "weren't found"),
        ("Senator arranged crime, 7 letters", {"length": "7", "clue": ""}, "clue is missing"),
        ("Senator arranged crime (7) T?E", {"length": "7", "pattern": "T?E"}, "fill 7 places"),
        ("Senator arranged crime (7), 9th is T",
         {"length": "7", "letters": [(9, "T")]}, "no place 9"),
        ("Senator arranged crime (7), starts with T",
         {"length": "7", "letters": [(1, "T"),
                                     (2, "R")]}, "letters R weren't found"),
        ("Senator arranged crime (99999)", {"length": "99999"}, "between 1 and 40"),
        ("Senator arranged crime (0)", {"length": "0"}, "between 1 and 40"),
        ("Senator arranged crime, long", {"length": "long"}, "should look like 7"),
        ("x" * 300 + " (7)", {"length": "7", "clue": "x" * 300}, "over 200"),
    ],
)  # fmt: skip
def test_what_is_wrong_with_an_own_clue_is_asked_about(
    page: Page, text: str, arguments: dict[str, Any], problem: str
) -> None:
    arguments = {"clue": "Senator arranged crime"} | arguments
    page.replies(want("own_clue", **arguments), say("Could you tell me?")).say(text)

    assert page.clue is None and page.last["text"] == "Could you tell me?"
    assert problem in page.llm.requests[-1]["messages"][-1]["content"]


def test_a_missing_length_can_follow_in_the_next_message(page: Page) -> None:
    clue = "Crime of broken Senator"
    page.practice().replies(want("own_clue", clue=clue), say("How many letters?")).say(clue)
    assert page.state["practice"] == 0 and not page.session.touched

    page.replies(want("own_clue", clue=clue, length="7")).say("7")
    assert page.state["words"] == clue.split() and page.state["known"]  # solved by code alone
    assert "every step checks out" in page.last["text"]
    assert "TREASON" not in json.dumps([page.messages, page.state])
    page.replies(say("It's TREASON."), say("Look at 'broken'.")).turn("indicator")
    assert page.last["text"] == "Look at 'broken'."  # typing the clue gave no answer away


COAT = "Cat eating nothing in jacket"


@pytest.mark.parametrize("finished", [True, False])
@pytest.mark.parametrize(
    ("text", "step"),
    [
        (f"{COAT}, 4 letters", {"clue": f"{COAT}, 4 letters", "length": "4"}),  # seen live
        (f"{COAT}, 4 letters", {"clue": COAT, "length": "4 letters"}),
        (f"{COAT}, 4 letters", {"clue": f"{COAT}, 4 letters"}),
        (f"{COAT} (4)", {"clue": f"{COAT} (4)", "want": "talk"}),
        (f"{COAT}, four letters.", {"clue": f"{COAT}, four letters.", "want": "practice_clue"}),
        (f"try {COAT} 4 letters", {"clue": COAT, "length": "4", "part": "technique"}),
        (f"{COAT}, 4 letters", {"clue": f"{COAT}, 4 letters", "length": "4", "want": "own_clue"}),
    ],
)
def test_a_typed_clue_is_opened_whatever_the_step_is_called(
    page: Page, text: str, step: dict[str, Any], finished: bool
) -> None:
    page.practice().session.finished = finished
    page.look().replies(want(**{"want": "show_part", "technique": "container"} | step))
    page.replies(LLMError("not solved here")).say(text)
    assert page.state["words"] == COAT.split() and len(page.state["cells"]) == 4
    assert page.chat.past[0].hints == []


@pytest.mark.parametrize(
    ("text", "step"),
    [
        ("is muddled rambles an anagram? 7 letters", {"clue": "muddled rambles", "length": "7"}),
        ("is muddled rambles an anagram? 7 letters",
         {"clue": "is muddled rambles an anagram? 7 letters", "length": "7"}),
        ("so rambles has 7 letters", {"clue": "so rambles has 7 letters"}),
        ("Little glass balls from muddled rambles (7)",
         {"clue": "Little glass balls from muddled rambles", "length": "7"}),
        ("tell me more", {"clue": COAT, "length": "4"}),  # not what they typed
        (COAT, {"clue": COAT, "length": "4"}),  # they gave no length
        (COAT, {"clue": COAT, "length": "long"}),
    ],
)  # fmt: skip
def test_talk_does_not_open_a_clue(page: Page, text: str, step: dict[str, Any]) -> None:
    page.practice().replies(want("show_part", **step), say("Hm.")).say(text)
    assert page.state["practice"] == 0 and page.last["text"] == "Hm."
    assert page.session.hints == [] and "couldn't be done" not in page.prompt()


def test_a_clue_repeated_in_another_step_is_opened_once(page: Page) -> None:
    clue = {"clue": f"{COAT}, 4 letters", "length": "4"}
    steps = both(want("show_part", **clue), want("known_letters", letters=[(1, "C")], **clue))
    page.practice().replies(steps, LLMError("not solved here")).say(f"{COAT}, 4 letters, C first")
    assert page.state["words"] == COAT.split() and page.state["cells"][0] == "C"
    assert len(page.chat.past) == 1


def test_the_length_and_letters_can_come_before_the_clue(page: Page) -> None:
    page.replies(say("What's the clue?")).say("7 letters, starts with T")
    clue = "Crime of broken Senator"
    page.replies(want("own_clue", clue=clue, length="7", letters=[(1, "T")])).say(clue)
    assert page.state["words"] == clue.split() and page.state["cells"][0] == "T"


def test_a_clue_whose_words_join_into_the_answer_gives_nothing_away(page: Page) -> None:
    page.replies(LLMError("down")).own("Car pet on the floor", "6")
    assert page.state["words"][0] == "Car"
    assert not page.session.typed("CARPET")  # typing the clue is not coming up with the answer


def test_the_length_of_an_open_clue_can_be_corrected(page: Page) -> None:
    page.replies(LLMError("down")).own(length="8")
    page.replies(
        want("own_clue", clue="Senator arranged wrongdoing", length="8"), say("It's open.")
    ).say("so, Senator arranged wrongdoing?")
    assert "open already" in page.prompt()
    page.replies(
        want("own_clue", clue="Senator arranged wrongdoing", length="7"), LLMError("down")
    ).say("sorry, 7")
    assert len(page.state["cells"]) == 7


# --- letters from crossing answers ---


def test_letters_can_be_added_changed_and_taken_out(page: Page) -> None:
    def told(text: str, *letters: tuple[int, str], **more: Any) -> list[str]:
        page.replies(want("known_letters", letters=letters, **more), say("Noted.")).say(text)
        return list(page.state["cells"])

    page.practice()
    assert told("I've got an R in third place now", (3, "R")) == ["", "", "R", "", "", "", ""]
    assert told("and M at the start", (1, "M")) == ["M", "", "R", "", "", "", ""]
    assert told("the last two are ES", (6, "E"), (-1, "S"))[5:] == ["E", "S"]
    assert told("M??B???", pattern="M??B???") == ["M", "", "R", "B", "", "E", "S"]
    assert told("scrap the third", (3, "?")) == ["M", "", "", "B", "", "E", "S"]
    assert told("ninth is B", (9, "B")) == ["M", "", "", "B", "", "E", "S"]
    assert "no place 9" in page.prompt()
    assert told("a letter", (2, "Z"))[1] == "" and "letters Z weren't found" in page.prompt()


@pytest.mark.parametrize(
    ("text", "reading", "cells"),
    [
        ("begins with ma", {"letters": [(1, "M"), (2, "A")]}, "MA     "),
        ("Ma at the start", {"pattern": "MA?????"}, "MA     "),
        ("ends in les and has an R third",
         {"letters": [(3, "R"), (5, "L"), (6, "E"), (7, "S")]}, "  R LES"),
        ("M-R-L-S", {"pattern": "M-R-L-S"}, "M R L S"),
        ("M--B---", {"pattern": "M--B---"}, "M  B   "),
        ("I have a T first", {"letters": [(1, "A")]}, " " * 7),  # that "a" is no letter
        ("begins with ma", {"letters": [(1, "M"), (3, "A")]}, " " * 7),
    ],
)  # fmt: skip
def test_ways_to_type_letters(page: Page, text: str, reading: dict[str, Any], cells: str) -> None:
    page.practice().replies(want("known_letters", **reading), say("Noted.")).say(text)
    assert "".join(c or " " for c in page.state["cells"]) == cells


def test_a_letter_that_cannot_be_right_is_raised_gently(page: Page) -> None:
    wrong = want("known_letters", letters=[(3, "X")])
    page.practice().replies(wrong, say("Worth checking letter 3.")).say("third is X")

    assert page.state["cells"][2] == "X"
    assert "letter 3 can't be right" in page.prompt() and "Don't say what" in page.prompt()


def test_letters_that_rule_out_a_rough_answer_hide_it(page: Page) -> None:
    wrong = want("known_letters", letters=[(5, "T")])
    unsolved(page).replies(wrong, say("It's TREASON."), say("Not what I had.")).say("I have a T")
    assert page.last["text"] == "Not what I had."  # still a secret
    assert page.options == ["thoughts"] and page.session.pattern == "????T??"
    assert "say you don't have one you trust yet" in page.prompt()
    page.replies(want("submit_guess", word="treason"), say("Letter 5 says no.")).turn(
        "message", "treason"
    )
    assert not page.state["finished"] and len(page.messages) == 1  # it doesn't "fit"

    right = want("known_letters", letters=[(5, "?"), (1, "T")])
    page.replies(right, say("Better.")).say("sorry, the T is first")
    assert page.options == ["thoughts", "best_guess"]


def test_a_new_guess_that_fits_the_letters_replaces_the_old_one(page: Page) -> None:
    page.tutor.dictionary = Dictionary(["treason", "senator"])
    unsolved(page).replies(want("known_letters", letters=[(1, "S")]))
    other = json.loads(json.dumps(UNPROVEN).replace("TREASON", "SENATOR"))
    page.replies(call("verify_parse", **other), say("TREASON is out."), say("Hm.")).say("S first")
    assert page.last["text"] == "Hm." and page.session.answer == "SENATOR"
    assert page.options == ["thoughts", "best_guess"]


# --- hints asked for by typing ---


def test_a_typed_hint_is_counted_and_highlighted(page: Page) -> None:
    page.practice().replies(want("show_part", part="indicator"), say("It's 'muddled'.")).say(
        "which word tells me what to do?"
    )

    assert page.state["highlights"] == {"indicator": [4]} and page.session.hints == ["indicator"]
    assert "They asked about the indicator" in page.prompt()
    page.replies(want("show_part", part="letter"), say("Look at the fodder.")).say("one letter?")
    assert page.state["cells"][0] == "M" and page.session.hints == ["indicator", "letter"]


def test_a_part_the_clue_does_not_have_is_not_shown(page: Page) -> None:
    page.practice(number=7).replies(  # a double definition
        want("show_part", part="indicator"), say("There isn't one.")
    ).say("what's the indicator?")
    assert page.state["highlights"] == {} and page.session.hints == []
    assert "has no indicator to show" in page.prompt()
    assert "indicator" not in offered(page, "part")
    reading = next(r for r in page.llm.requests if r["json_schema"])
    assert "Parts it has now: definition, technique, letter, reveal." in str(reading["messages"])

    unsolved(page).replies(want("show_part", part="definition"), say("I'm not sure.")).say("def?")
    assert page.state["highlights"] == {} and page.session.hints == []


def test_a_letter_whose_explanation_failed_is_given_again(page: Page) -> None:
    page.practice().replies(RateLimitedError("quota")).turn("letter")
    page.replies(say("From the fodder.")).turn("letter")
    assert page.state["cells"][:2] == ["M", ""] and page.messages[0]["text"] == "Letter 1 is M."
    page.replies(say("Again.")).turn("letter")
    assert page.state["cells"][:2] == ["M", "A"]


# --- several wishes in one message ---


def test_letters_after_an_own_clue_are_part_of_it(page: Page) -> None:
    clue = "Crime of broken Senator"
    page.practice().replies(
        both(want("own_clue", clue=clue, length="7"), want("known_letters", letters=[(1, "T")]))
    ).say(f"{clue} (7), starts with T")
    assert page.state["cells"][0] == "T" and page.last["text"] == SOLVED_START

    wrong = want("known_letters", letters=[(1, "Q")])
    page.practice().replies(
        both(want("own_clue", clue="Broken Senator in crime", length="7"), wrong)
    )
    page.say("Broken Senator in crime (7)")
    assert page.last["text"].endswith(NOT_ALL)


def test_letters_for_a_clue_that_could_not_be_opened_are_not_for_this_one(page: Page) -> None:
    letters = want("known_letters", letters=[(1, "T")])
    page.practice().replies(both(want("own_clue", clue="Senator arranged crime"), letters))
    page.replies(say("How long is it?")).say("Senator arranged crime, starts with T")
    assert page.session.pattern is None and page.last["text"] == "How long is it?"


def test_a_hint_for_the_clue_they_leave_is_not_counted(page: Page) -> None:
    definition = want("show_part", part="definition")
    page.practice().replies(both(definition, want("practice_clue")))
    page.say("What was the definition? Then another one")
    assert page.last["text"] == f"{PRACTICE_AGAIN} {NOT_ALL}"
    assert page.chat.past[0].hints == [] and page.chat.past[0].shown == set()

    page.replies(both(want("practice_clue", technique="container"), definition)).say("another, def")
    page.replies(both(definition, want("practice_clue", technique="container")), say("The end."))
    page.say("definition? then another container")  # there is none, so the hint can be given
    assert page.session.hints == ["definition"] and page.last["text"] == "The end."


def test_a_remark_beside_another_clue_is_no_unfinished_business(page: Page) -> None:
    page.practice().replies(both(want("talk"), want("practice_clue"))).say("thanks! another one")
    assert page.last["text"] == PRACTICE_AGAIN


# --- moving on ---


def test_a_clue_typed_in_again_is_the_one_they_left(page: Page) -> None:
    left = unsolved(page).replies(say("Hm.")).say("is it a crime?").session
    page.replies(want("known_letters", letters=[(1, "T")]), say("Noted.")).say("T first")
    page.replies(want("practice_clue")).say("another")
    page.replies(want("own_clue", clue=left.clue.lower(), letters=[(2, "R")]))
    page.say("back to senator arranged wrongdoing, R second")

    assert page.session is left and page.last["text"] == REOPENED
    assert page.state["cells"][:3] == ["T", "R", ""] and left not in page.chat.past
    assert page.llm.replies == []  # not solved again

    page.replies(want("own_clue", clue=left.clue, length="8"), LLMError("down"))
    page.say(f"no, {left.clue} (8)")
    assert page.session is not left and len(page.state["cells"]) == 8


def test_a_practice_clue_typed_in_is_a_practice_clue(page: Page) -> None:
    clue = practice_clues()[0].clue
    page.replies(want("own_clue", clue=clue)).say(clue)
    assert page.state["practice"] == 0 and page.state["known"]
    assert page.last["text"] == PRACTICE_START


def test_a_clue_revealed_the_second_time_can_be_talked_about(page: Page) -> None:
    page.practice(number=0).practice(number=0).replies(say("So.")).turn("reveal").practice()
    page.replies(say("That was MARBLES.")).say("what was the last answer?")
    assert page.last["text"] == "That was MARBLES."


def test_a_clue_they_left_does_not_block_another_recap(page: Page) -> None:
    left = Worksheet.model_validate(PROVEN | {"answer": "SELBMAR"})  # rambles backwards
    page.practice().chat.past.append(Session("Some clue", "7", worksheet=left, known=True))
    page.replies(say("'rambles' muddled is MARBLES.")).guess("marbles")
    assert page.last["text"] == "'rambles' muddled is MARBLES."


def test_what_was_typed_before_the_first_clue_is_not_kept(page: Page) -> None:
    page.replies(say("Hm.")).say("Quiet fruit upset").turn("practice")
    assert page.chat.loose == []
    assert page.tutor._problem(page.chat, 'Yours was "Quiet fruit upset (5)".') == ""


def test_the_answer_of_a_clue_they_left_stays_secret(page: Page) -> None:
    page.practice().replies(want("practice_clue")).say("skip this")
    page.replies(say("That was MARBLES."), say("You left it unsolved.")).say("what was the last?")

    assert page.last["text"] == "You left it unsolved."
    assert "left these clues unfinished: Little glass balls" in page.prompt()
    page.replies(say("Yes: MARBLES.")).say("was it marbles?")  # their own word
    assert page.last["text"] == "Yes: MARBLES."


def test_the_answer_of_a_finished_clue_can_be_talked_about(page: Page) -> None:
    page.practice().replies(say("Yes.")).guess("marbles")
    page.turn("practice").replies(say("That was MARBLES.")).say("what was the last answer?")
    assert page.last["text"] == "That was MARBLES." and "unfinished:" not in page.prompt()


def test_a_clue_left_and_later_solved_can_be_recapped(page: Page) -> None:
    page.practice().practice(number=0).replies(say("MARBLES it is.")).guess("marbles")
    assert page.last["text"] == "MARBLES it is."


def test_the_secrecy_of_a_new_clue_starts_afresh(page: Page) -> None:
    page.replies(want("practice_clue")).say("a clue, but not about marbles")
    page.replies(say("It's MARBLES."), say("Have a go.")).say("so?")
    assert page.last["text"] == "Have a go."


def test_progress_without_a_database(page: Page) -> None:
    page.replies(want("progress"), say("Nothing is saved.")).say("how am I doing?")
    assert "nothing is being saved" in page.prompt()
