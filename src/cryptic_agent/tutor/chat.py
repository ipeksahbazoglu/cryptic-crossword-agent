"""The tutor: sessions, and what happens in one turn of the chat.

The model reasons and does the talking. Code decides only what it can be certain of:
whether the parse is known (so which options to offer), whether a guess is the answer,
which clue words to highlight, and whether a reply gives the answer away.

    practice()    a built-in clue, parse known
    own_clue()    the user's clue; its "start" turn runs the Solver
    turn()        a button, a guess or a typed message -> what to show in the chat

Knows nothing about the web: web.py is a thin layer over this. A turn is slow and blocking;
it opens its own lexicon connection, so turns of different sessions can run in different
threads. One session takes one turn at a time (`Session.lock`).
"""

import logging
import re
import threading
import time
import unicodedata
import uuid
from collections.abc import Callable, Collection
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from cryptic_agent.agent.charade import LINK_WORDS
from cryptic_agent.agent.solver import MAX_RESULT_CHARS, Solver, Step
from cryptic_agent.agent.tools import Tool, Toolbox
from cryptic_agent.agent.verify import Verdict, verify
from cryptic_agent.agent.worksheet import WORKSHEET_SCHEMA, Worksheet
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.llm.client import (
    Completion,
    Effort,
    InvalidToolCallError,
    LLMClient,
    LLMError,
    Message,
    RateLimitedError,
)
from cryptic_agent.mcp_server import ENUMERATION
from cryptic_agent.models import (
    enumeration_lengths,
    normalize_answer,
    normalize_phrase,
)
from cryptic_agent.tools.dictionary import Dictionary
from cryptic_agent.tutor import prompts
from cryptic_agent.tutor.highlight import Part, highlights
from cryptic_agent.tutor.leaks import leaks, mentions
from cryptic_agent.tutor.practice import practice_clues
from cryptic_agent.tutor.store import (
    NOT_SAVING,
    Event,
    Kind,
    MadeBy,
    Parse,
    Record,
    Store,
    StoreError,
)

logger = logging.getLogger(__name__)

MAX_ROUNDS = 4  # model calls that may use tools, per turn
MAX_TOKENS = 2500  # per call, hidden reasoning included
HISTORY = 8  # chat messages the model is sent again each turn (free tier: 8,000 tokens/min)
MAX_HISTORY_CHARS = 800  # of each of them
MAX_CLUE_CHARS = 200
MAX_LETTERS = 40
MAX_SESSIONS = 50  # the oldest is dropped after this

Action = Literal[
    "start",
    "message",
    "guess",
    "thoughts",
    "best_guess",
    "definition",
    "indicator",
    "fodder",
    "technique",
    "blocks",
    "letter",
    "reveal",
    "recap",
]

LABELS: dict[Action, str] = {
    "start": "Try again",
    "thoughts": "Yes, share your thoughts",
    "best_guess": "Show your best guess",
    "definition": "Definition",
    "indicator": "Indicator",
    "fodder": "Fodder",
    "technique": "Technique",
    "blocks": "Building blocks",
    "letter": "A letter",
    "reveal": "Reveal",
    "recap": "Recap",
}
SHOWS: dict[Action, tuple[Part, ...]] = {  # what each option highlights in the clue
    "definition": ("definition",),
    "indicator": ("indicator",),
    "fodder": ("fodder",),
    "technique": ("indicator",),
    "blocks": ("fodder",),
}
HINTS: tuple[Action, ...] = (*SHOWS, "letter")  # counted while the answer isn't out
NO_LETTERS = ("double_definition", "cryptic_definition")  # no fodder, no indicator

# Shown while the user waits. Never the letters or words being tested.
PROGRESS = {
    "find_anagrams": "testing an anagram…",
    "check_hidden_word": "looking for hidden words…",
    "reverse_letters": "reading letters backwards…",
    "select_letters": "picking out letters…",
    "check_answer": "checking that a word fits…",
    "definition_answers": "looking through past clues…",
    "synonyms": "opening the thesaurus…",
    "abbreviations": "looking up abbreviations…",
    "indicator_types": "weighing up an indicator…",
    "verify_parse": "checking the whole parse…",
    "submit_guess": "checking your answer…",
}
THINKING = "thinking…"
SOLVING = "solving…"

PRACTICE_START = (
    "Here's one of mine, so I know exactly how it works. Have a go: type a guess, tell me your "
    "theory, or ask about any part below."
)
SOLVED_START = (
    "I've solved this one, and every step checks out. Type a guess, tell me your theory, or ask "
    "about any part below."
)
UNSURE_START = (
    "I've had a go at this, but I'm not certain how it works. Do you want my thoughts on what "
    "each part could be? Or tell me yours first."
)
UNLOCKED = "That parse is proven: every step checks out. You can now ask about any part below."
OUT_OF_QUOTA = (
    "I've used up my allowance with the AI service for now. Your clue and our chat are safe: "
    "try again in a few minutes, or tomorrow if it was today's allowance."
)
NOTHING_LEFT = (
    "You've tried every practice clue I have for now. Any you didn't solve will come back two "
    "weeks after you last saw it. Meanwhile, bring me a clue of your own."
)
TROUBLE = "Something went wrong while I was thinking. Nothing is lost: please try that again."
# Whatever the answer is, one of these doesn't contain it (PART is in the first).
FALLBACKS = (
    "I can't find a way to say that without giving the answer away. Try asking me about one "
    "part of the clue, or tell me what you've worked out so far.",
    "Sorry, my reply would have said too much. Which word looks like an instruction?",
)

YES = re.compile(r"(yes|yeah|yep|yup|sure|ok|okay|go on|please)(,? please)?[.!]*", re.I)
GIVE_UP = re.compile(
    r"(i give up|reveal( it| the answer)?|(just )?(tell|show|give) me the answer"
    r"|what('s| is) (the|your) (answer|best guess))( please)?[.!?]*",
    re.I,
)


class InvalidInputError(ValueError):
    """The user asked for something that can't be done; the message is for them."""


@dataclass(frozen=True)
class Shown:
    """One message for the chat. notice: a fact from code. tutor: the model's words,
    `tentative` when nothing about the clue is proven. error: the model was unavailable."""

    kind: Literal["notice", "tutor", "error"]
    text: str
    tentative: bool = False


@dataclass
class Session:
    """One clue being worked on."""

    clue: str
    enumeration: str
    pattern: str | None = None  # crossing letters, '?' for unknown, one per letter
    practice: int | None = None  # place in practice_clues(), or minus the id of another
    worksheet: Worksheet | None = None  # proven if `known`, else the best rough parse
    verdict: Verdict | None = None
    known: bool = False
    started: bool = False
    thoughts_given: bool = False
    finished: bool = False  # solved, or the answer shown
    recapped: bool = False
    given: set[int] = field(default_factory=set)  # positions of letters given as hints
    shown: set[Part] = field(default_factory=set)  # parts highlighted so far
    said: list[str] = field(default_factory=list)  # everything the user typed
    replies: list[str] = field(default_factory=list)  # everything the model was heard to say
    offered: set[str] = field(default_factory=set)  # words the user gave as their answer
    tried: set[str] = field(default_factory=set)  # answers the model has tested as a full parse
    solver_answer: str = ""  # what the solver found by itself
    last_used: float = field(default_factory=time.monotonic)
    history: list[Message] = field(default_factory=list)
    made_by: MadeBy = "solver"  # who the parse came from
    touched: bool = False  # the user has done something, not only opened it
    revealed: bool = False  # finished because they were shown the answer
    hints: list[str] = field(default_factory=list)  # options used before the answer was out
    wrong_guesses: int = 0
    missed: set[str] = field(default_factory=set)  # wrong guesses counted this turn
    cost: int | None = None  # tokens of this turn's reply
    progress: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def answer(self) -> str:
        return normalize_answer(self.worksheet.answer) if self.worksheet else ""

    def typed(self, answer: str) -> bool:
        """Has the user typed this word themselves, for whatever reason?"""
        return any(mentions(answer, text) for text in self.said)

    def gives_away(self, text: str) -> bool:
        """Would this reply tell the user an answer they have not come up with?"""
        if self.finished:
            return False
        answers = {self.answer} if self.known else {self.answer, *self.tried}
        return any(leaks(a, text, self.clue) for a in answers if not self.typed(a)) or (
            self.known and not self.typed(self.answer) and self._completes_pieces(text)
        )

    def _completes_pieces(self, text: str) -> bool:
        """Does this reply hand over the last of the letters that build the answer? Pieces
        the clue prints or the user found are no secret, and a single one is a fair hint."""
        steps = self.worksheet.wordplay if self.worksheet else []
        theirs = [self.clue, *self.said]
        pieces = {
            piece
            for piece in {normalize_answer(s.produces) for s in steps} - {"", self.answer}
            if not any(_has_piece(piece, t) for t in theirs)
        }
        before = {p for p in pieces if any(_has_piece(p, t) for t in self.replies)}
        now = {p for p in pieces if _has_piece(p, text)}
        return len(pieces) > 1 and bool(now - before) and now | before == pieces

    def finish(self) -> None:
        self.finished = True
        self.shown = {"definition", "indicator", "fodder"}

    def cells(self) -> list[str]:
        """The answer boxes: "" where the letter is not known yet."""
        if self.finished:
            return list(self.answer)
        slots = self.pattern or "?" * sum(enumeration_lengths(self.enumeration))
        return [
            self.answer[i] if i in self.given else c.replace("?", "") for i, c in enumerate(slots)
        ]

    def options(self) -> list[Action]:
        """The buttons to show: only what this clue has, and only when it is certain."""
        if not self.started:
            return ["start"]
        if not self.known or not self.worksheet:
            unproven: dict[Action, bool] = {
                "thoughts": not self.thoughts_given and not self.finished,
                "best_guess": self.worksheet is not None and not self.finished,
                "recap": self.finished and not self.recapped,
            }
            return [action for action, offer in unproven.items() if offer]
        steps = [s for s in self.worksheet.wordplay if s.mechanism not in NO_LETTERS]
        parts: dict[Action, bool] = {
            "definition": bool(self.worksheet.definitions),
            "indicator": any(s.indicator for s in steps),
            "fodder": bool(steps),
            "technique": bool(self.worksheet.wordplay),
            "blocks": len(steps) > 1 or any(s.mechanism == "charade" for s in steps),
            "letter": not self.finished and self.cells().count("") > 1,
            "reveal": not self.finished,
            "recap": self.finished and not self.recapped,
        }
        return [action for action, offer in parts.items() if offer]

    def state(self) -> dict[str, Any]:
        """What the page may know: never the answer before it is out."""
        found = highlights(self.clue, self.worksheet) if self.worksheet else {}
        return {
            "id": self.id,
            "practice": self.practice,
            "words": self.clue.split(),
            "enumeration": self.enumeration,
            "lengths": enumeration_lengths(self.enumeration),
            "cells": self.cells(),
            "known": self.known,
            "finished": self.finished,
            "options": [{"id": o, "label": LABELS[o]} for o in self.options()],
            "highlights": {part: found[part] for part in found if part in self.shown},
        }


class Snapshot(BaseModel):
    """What is saved of a Session so that it can carry on after a restart."""

    model_config = ConfigDict(from_attributes=True)

    clue: str
    enumeration: str
    pattern: str | None
    practice: int | None
    worksheet: Worksheet | None
    verdict: Verdict | None
    known: bool
    started: bool
    thoughts_given: bool
    finished: bool
    recapped: bool
    given: set[int]
    shown: set[Part]
    said: list[str]
    replies: list[str]
    offered: set[str]
    tried: set[str]
    solver_answer: str
    history: list[Message]
    made_by: MadeBy
    touched: bool
    revealed: bool
    hints: list[str]
    wrong_guesses: int


def _record(session: Session) -> Record:
    state = "playing" if session.touched else "opened"
    if session.finished:
        state = "revealed" if session.revealed else "solved"
    parse = None
    if session.worksheet:
        unsure = session.verdict is not None and session.verdict.status == "unsure"
        parse = Parse(
            worksheet=session.worksheet,
            made_by=session.made_by,
            status="known" if session.known else "unsure" if unsure else "pencilled",
        )
    return Record(
        id=session.id,
        clue=session.clue,
        enumeration=session.enumeration,
        answer=session.answer if session.known else None,
        mode="own clue" if session.practice is None else "practice",
        state=state,
        hints_used=session.hints,
        wrong_guesses=session.wrong_guesses,
        parse=parse,
        snapshot=Snapshot.model_validate(session).model_dump(mode="json"),
    )


@dataclass
class Tutor:
    llm: LLMClient
    dictionary: Dictionary
    lexicon_path: Path | None = None  # None: the default one
    exclude_urls: Collection[str] = ()  # hides puzzles from every lookup, for evaluation
    sessions: dict[str, Session] = field(default_factory=dict)
    adding: threading.Lock = field(default_factory=threading.Lock)
    store: Store | None = None  # None: sessions live in memory only
    warning: str = ""  # why nothing is being saved, for the page

    # --- starting a clue ---

    def practice(self, seen: Collection[int] = ()) -> Session:
        """With a database, the clue it picks (InvalidInputError: none left for now).
        Without, the first built-in clue not in `seen`, or else the first one; never one
        solved since the server started."""
        clues = practice_clues()
        if self.store:
            try:
                pick = self.store.next_practice()
            except StoreError as exc:
                logger.warning("couldn't choose from the database: %s", exc)
            else:
                if pick is None:
                    raise InvalidInputError(NOTHING_LEFT)
                return self._new(
                    Session(
                        pick.clue,
                        pick.enumeration,
                        practice=next(
                            (i for i, c in enumerate(clues) if c.clue == pick.clue), -pick.clue_id
                        ),
                        worksheet=pick.worksheet,
                        known=True,
                        made_by=pick.made_by,
                    )
                )
        solved = {s.clue for s in list(self.sessions.values()) if s.finished and not s.revealed}
        unsolved = [i for i, c in enumerate(clues) if c.clue not in solved]
        if not unsolved:
            raise InvalidInputError(NOTHING_LEFT)
        number = next((i for i in unsolved if i not in seen), unsolved[0])
        chosen = clues[number]
        return self._new(
            Session(
                chosen.clue,
                chosen.enumeration,
                practice=number,
                worksheet=chosen.worksheet,
                known=True,
                made_by="builtin",
            )
        )

    def own_clue(self, clue: str, enumeration: str, pattern: str = "") -> Session:
        """The user's clue, not yet solved. InvalidInputError says what is wrong with it."""
        clue, enumeration = " ".join(clue.split()), enumeration.strip()
        if pasted := re.search(r"\s*\(([\d\s,\-–]+)\)$", clue):  # "Senator arranged crime (7)"
            clue, enumeration = clue[: pasted.start()], enumeration or pasted[1]
        if not re.search(r"[A-Za-z]", clue) or len(clue) > MAX_CLUE_CHARS:
            raise InvalidInputError(f"Please type a clue of up to {MAX_CLUE_CHARS} characters.")
        if not re.match(ENUMERATION, enumeration, re.ASCII):
            raise InvalidInputError("The length should look like 7, or 3,4 for two words.")
        enumeration = re.sub(r"[()\s]", "", enumeration)
        lengths = enumeration_lengths(enumeration)
        total = sum(lengths)
        if min(lengths) < 1 or total > MAX_LETTERS:
            raise InvalidInputError(f"The answer should have between 1 and {MAX_LETTERS} letters.")
        slots = re.sub(r"[_.]", "?", re.sub(r"[\s,\-]", "", pattern)).upper()
        if slots and not (re.fullmatch(r"[A-Z?]+", slots) and len(slots) == total):
            raise InvalidInputError(
                f"The known letters should fill {total} places, with ? for a gap."
            )
        return self._new(Session(clue, enumeration, slots or None))

    def find(self, session_id: str) -> Session | None:
        """An open session, or a saved one brought back. StoreError: can't look."""
        session = self.sessions.get(session_id)
        if not self.store:
            return session
        if session:
            if not session.lock.locked() and self.store.pruned(session_id):
                self.sessions.pop(session_id, None)
                return None
            return session
        saved = self.store.load(session_id)
        if saved is None:
            return None
        try:
            snapshot = Snapshot.model_validate(saved)
        except ValidationError as exc:  # saved by another version of the tutor
            logger.warning("can't restore session %s: %s", session_id, exc)
            return None
        return self._add(Session(id=session_id, **dict(snapshot)))

    def saving_warning(self) -> str:
        """What the page should say about saving; "" when all is well."""
        return NOT_SAVING if self.store and self.store.failed else self.warning

    def _new(self, session: Session) -> Session:
        self._add(session)
        if self.store:
            self.store.start(_record(session))
        return session

    def _add(self, session: Session) -> Session:
        with self.adding:
            while len(self.sessions) >= MAX_SESSIONS:
                idle = [s for s in self.sessions.values() if not s.lock.locked()]
                if not idle:
                    break
                self.sessions.pop(min(idle, key=lambda s: s.last_used).id, None)
            return self.sessions.setdefault(session.id, session)  # two loads: one wins

    # --- one turn ---

    def turn(self, session: Session, action: Action, text: str = "") -> list[Shown]:
        """Do what the user asked and return the messages to show. The caller holds
        `session.lock`. InvalidInputError: that action isn't available now."""
        text = text.strip()
        session.last_used = time.monotonic()
        session.cost = None
        session.missed.clear()
        typed = text
        if action == "message":
            action, text = _understand(session, text)
        if action in ("message", "guess"):
            if not session.started:
                raise InvalidInputError("I haven't looked at this clue yet.")
            if not text:
                raise InvalidInputError("Please type something first.")
            if action == "guess" and session.finished:
                raise InvalidInputError("This clue is finished. Try another one.")
        elif action not in session.options():
            raise InvalidInputError("That isn't available for this clue right now.")

        session.touched = session.touched or action != "start"
        if self.store:
            self.store.save(_record(session), _asked(action, text, typed))
        messages: list[Shown] = []
        was_known = session.known
        session.progress = SOLVING if action == "start" else THINKING
        try:
            with closing(Lexicon(self.lexicon_path)) as lexicon:
                toolbox = Toolbox(self.dictionary, lexicon, self.exclude_urls)
                self._act(session, action, text, toolbox, messages)
        except RateLimitedError as exc:
            logger.warning("out of quota: %s", exc)
            messages.append(Shown("error", OUT_OF_QUOTA))
        except LLMError as exc:
            logger.warning("the model failed: %s", exc)
            messages.append(Shown("error", TROUBLE))
        finally:
            session.progress = ""
        if session.known and not was_known and action != "start":
            messages.append(Shown("notice", UNLOCKED))
            if session.answer in session.offered:
                session.finish()
        if self.store:
            replies = [
                Event(
                    "message",
                    {"from": m.kind, "text": m.text, "tentative": m.tentative},
                    session.cost if m.kind == "tutor" else None,
                )
                for m in messages
            ]
            self.store.save(_record(session), replies)
        return messages

    def _act(
        self, session: Session, action: Action, text: str, toolbox: Toolbox, messages: list[Shown]
    ) -> None:
        def notice(fact: str) -> None:
            messages.append(Shown("notice", fact))

        def tutor(said: str, instruction: str, tools: Toolbox | None = None) -> None:
            reply = self._reply(session, said, instruction, tools)
            messages.append(Shown("tutor", reply, tentative=not session.known))

        def finish(said: str) -> None:
            session.finish()
            tutor(said, prompts.recap(session.answer, known=session.known))
            session.recapped = True

        if action in HINTS and not session.finished and action not in session.hints:
            session.hints.append(action)
        if action in ("reveal", "best_guess"):
            session.revealed = True
        if action == "start":
            messages.append(self._start(session, toolbox))
        elif action == "reveal":
            notice(f"The answer is {session.answer}.")
            finish("Show me the answer.")
        elif action == "best_guess":
            notice(f"My best guess is {session.answer}. It fits, but I can't prove it.")
            finish("Show me your best guess.")
        elif action == "recap":  # when the first one failed
            finish("Recap the clue for me.")
        elif action == "guess":
            session.said.append(text)
            guess = normalize_answer(text)
            outcome, fact = _judge(session, guess)
            if fact:
                notice(fact)
            if session.finished:
                finish(f"My guess: {guess}")
            elif outcome != "wrong length":
                tutor(f"My guess: {guess}", prompts.guess_note(outcome, guess), toolbox)
        elif action == "message":
            session.said.append(text)
            was_finished = session.finished
            if not was_finished:
                _add_submit_guess(session, toolbox, text, notice)
            tutor(text, _checked(session, text), toolbox)
            if session.finished and not was_finished:  # the reply was the recap
                session.recapped = True
        elif action == "thoughts":
            tutor("Yes, share your thoughts.", prompts.ASKED["thoughts"], toolbox)
            session.thoughts_given = messages[-1].text not in FALLBACKS
        elif action == "letter":
            position = session.cells().index("")
            letter = session.answer[position]
            session.given.add(position)
            notice(f"Letter {position + 1} is {letter}.")
            instruction = prompts.ASKED["letter"].format(position=position + 1, letter=letter)
            tutor("Give me a letter.", instruction)
        else:
            session.shown.update(SHOWS[action])
            tutor(f"Tell me about the {LABELS[action].lower()}.", prompts.ASKED[action])

    def _start(self, session: Session, toolbox: Toolbox) -> Shown:
        """Practice clues are known already; the user's own clue is solved first."""
        opening = PRACTICE_START
        if not session.known:

            def progress(step: Step) -> None:
                session.progress = PROGRESS.get(step.tool, SOLVING)
                if step.kind == "tool":
                    self._log_tool(session, step.tool, step.arguments, step.result)

            solved = Solver(self.llm, toolbox, on_step=progress).solve(
                session.clue, session.enumeration, pattern=session.pattern
            )
            logger.info("solve: %d tokens (tier %s)", solved.usage.total_tokens, solved.tier)
            # "unsure" means the answer doesn't even fit: nothing worth passing on.
            if solved.verdict and solved.verdict.status != "unsure":
                session.worksheet, session.verdict = solved.worksheet, solved.verdict
                session.solver_answer = session.answer
                session.known = solved.verdict.status == "confirmed"
            opening = SOLVED_START if session.known else UNSURE_START
        session.started = True
        session.history.append({"role": "assistant", "content": opening})
        return Shown("tutor", opening)

    # --- talking to the model ---

    def _reply(self, session: Session, said: str, instruction: str, toolbox: Toolbox | None) -> str:
        """The model's reply, after any tool calls, checked for the answer."""
        began, tokens = time.monotonic(), 0
        judging = toolbox is not None or not session.known
        system = prompts.system_prompt(
            session.clue,
            session.enumeration,
            session.pattern,
            session.worksheet,
            session.verdict,
            known=session.known,
            secret=not session.finished,
        )
        if not session.known:
            instruction += "\n" + prompts.UNPROVEN
        messages: list[Message] = [
            {"role": "system", "content": system},
            *session.history[-HISTORY:],
            {"role": "user", "content": said},
            {"role": "system", "content": instruction},
        ]

        def ask(tools: list[dict[str, Any]] | None = None) -> Completion:
            nonlocal tokens
            # Explaining a known part is easy; judging their idea or an unknown parse is not.
            effort: Effort = "medium" if judging else "low"
            reply = self.llm.complete(messages, tools=tools, max_tokens=MAX_TOKENS, effort=effort)
            tokens += reply.usage.total_tokens
            return reply

        def words() -> str:
            """A reply without tools. Now and then one comes back empty: ask once more."""
            for _ in range(2):
                try:
                    if text := _plain(ask().content):
                        return text
                except InvalidToolCallError:
                    pass
                messages.append({"role": "system", "content": prompts.IN_WORDS})
            raise LLMError("the model replied with nothing")

        text = ""
        if toolbox is not None:
            self._add_verify(session, toolbox)
            text = self._use_tools(session, messages, toolbox, ask)
        text = text or words()
        if session.gives_away(text):
            logger.info("the reply gave the answer away: asking for another wording")
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "system", "content": prompts.REWORD})
            text = words()
            if session.gives_away(text):
                logger.warning("the second wording gave it away too: showing the fallback")
                text = FALLBACKS[1] if session.gives_away(FALLBACKS[0]) else FALLBACKS[0]
        session.replies.append(text)
        session.cost = tokens
        logger.info("turn: %d tokens, %.1fs", tokens, time.monotonic() - began)
        session.history += [
            {"role": "user", "content": said[:MAX_HISTORY_CHARS]},
            {"role": "assistant", "content": text[:MAX_HISTORY_CHARS]},
        ]
        return text

    def _use_tools(
        self,
        session: Session,
        messages: list[Message],
        toolbox: Toolbox,
        ask: Callable[[list[dict[str, Any]]], Completion],
    ) -> str:
        """Let the model call tools until it answers in words; "" if it never does."""
        for _ in range(MAX_ROUNDS):
            try:
                reply = ask(toolbox.specs())
            except InvalidToolCallError:
                messages.append({"role": "user", "content": "Use only the tools provided."})
                continue
            if not reply.tool_calls:
                return _plain(reply.content)
            messages.append(reply.as_message())
            for call in reply.tool_calls:
                session.progress = PROGRESS.get(call.name, THINKING)
                result = toolbox.run(call.name, call.arguments)[:MAX_RESULT_CHARS]
                self._log_tool(session, call.name, call.arguments, result)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
            session.progress = THINKING
        messages.append({"role": "system", "content": prompts.IN_WORDS})
        return ""

    def _log_tool(
        self, session: Session, tool: str, arguments: dict[str, Any], result: str
    ) -> None:
        if self.store:
            payload = {"tool": tool, "arguments": arguments, "result": result[:MAX_RESULT_CHARS]}
            self.store.log(session.id, Event("tool", payload))

    def _add_verify(self, session: Session, toolbox: Toolbox) -> None:
        """Give the model `verify` for this clue. A confirmed parse becomes the known one."""

        def verify_parse(**worksheet: Any) -> dict[str, Any]:
            sheet = Worksheet.model_validate(worksheet)
            verdict = verify(
                sheet,
                session.clue,
                session.enumeration,
                toolbox.dictionary,
                pattern=session.pattern,
                lexicon=toolbox.lexicon,
                exclude_urls=toolbox.exclude_urls,
            )
            session.tried.add(verdict.answer)
            confirmed = verdict.status == "confirmed"
            if confirmed and not session.known:
                if verdict.answer != session.answer:  # what they were shown was another one
                    session.finished = session.recapped = session.revealed = False
                    session.shown.clear()
                session.worksheet, session.verdict, session.known = sheet, verdict, True
                session.made_by = "tutor"
            elif verdict.status == "pencilled" and session.worksheet is None:
                # The solver found nothing: now there is a best guess the user can ask for.
                session.worksheet, session.verdict = sheet, verdict
                session.made_by = "tutor"
            result: dict[str, Any] = {
                "status": verdict.status,
                "problems": [f"{c.name}: {c.detail}" for c in verdict.checks if not c.passed],
            }
            if verdict.answer not in session.offered and not session.finished:
                result["note"] = prompts.NOT_OFFERED
            elif confirmed:
                result["note"] = prompts.OFFERED_ALREADY
            return result

        toolbox.tools["verify_parse"] = Tool(
            "verify_parse", prompts.VERIFY_PARSE, WORKSHEET_SCHEMA, verify_parse
        )


def _asked(action: Action, text: str, typed: str) -> list[Event]:
    """What the user did, as their side of the chat showed it."""
    if action == "start":
        return []
    kind: Kind = "tap"
    shown = LABELS.get(action, "")
    if action in ("reveal", "best_guess"):
        kind = "reveal"
    elif action == "guess":
        kind, shown = "guess", f"My answer: {text.upper()}"
    if typed and action != "guess":  # typed words, even when they only meant a button
        shown = typed
        kind = "message" if action == "message" else kind
    return [Event(kind, {"from": "user", "text": shown, "action": action})]


def _understand(session: Session, text: str) -> tuple[Action, str]:
    """Typed text that is nothing but a button or the answer needs no model to understand."""
    options = session.options()
    if "thoughts" in options and YES.fullmatch(text):
        return "thoughts", ""
    if GIVE_UP.fullmatch(text):
        if "reveal" in options:
            return "reveal", ""
        if "best_guess" in options:
            return "best_guess", ""
    if session.answer and not session.finished and normalize_answer(text) == session.answer:
        return "guess", session.answer
    return "message", text


def _judge(session: Session, guess: str) -> tuple[prompts.Outcome, str]:
    """Compare a word offered as the answer with ours, and mark the clue solved if it is.
    Returns the outcome and what to tell the user as a fact, if anything is certain."""
    session.offered.add(guess)
    size = len(session.cells())
    wrong = len(guess) != size or (session.known and guess != session.answer)
    if wrong and guess not in session.missed:
        session.missed.add(guess)
        session.wrong_guesses += 1
    if len(guess) != size:
        return "wrong length", f"That has {len(guess)} letters, and the answer has {size}."
    if guess == session.answer:
        session.finish()
        if session.known:
            return "right", f"Yes, {guess} is right."
        mine = ", and I had it too" if guess == session.solver_answer else ""
        return "fits but unproven", f"{guess} fits{mine}, but I can't prove it."
    return ("wrong", f"It's not {guess}.") if session.known else ("untested", "")


def _add_submit_guess(
    session: Session, toolbox: Toolbox, message: str, notice: Callable[[str], None]
) -> None:
    """Let the model say "this is their guess": understanding people is its job, comparing
    words is code's. Only a word in this very message counts, so it can't guess for them."""

    def submit_guess(word: str) -> dict[str, str]:
        guess = normalize_answer(word)
        if session.finished:
            return {"error": "The clue is finished already."}
        if not mentions(guess, message):
            return {"error": "They did not type that word in this message, so it is no guess."}
        outcome, fact = _judge(session, guess)
        if fact:
            notice(fact)
        return {"result": outcome, "note": prompts.guess_note(outcome, guess)}

    toolbox.tools["submit_guess"] = Tool(
        "submit_guess", prompts.SUBMIT_GUESS, prompts.SUBMIT_GUESS_ARGS, submit_guess
    )


def _has_piece(piece: str, text: str) -> bool:
    """Whether a text names these letters: 'butter', BUTTER, or R but not just any r."""
    if len(piece) == 1 or piece.lower() in LINK_WORDS:
        return re.search(rf"\b{piece}\b|['‘“\"]{piece.lower()}['’”\"]", text) is not None
    return f" {piece.lower()} " in f" {normalize_phrase(text)} "


def _checked(session: Session, text: str) -> str:
    """The instruction for a typed message, with what code knows about it."""
    if session.finished or not session.answer:
        return prompts.REPLY
    if mentions(session.answer, text):
        return prompts.HAS_ANSWER
    note = prompts.NO_ANSWER if session.known else prompts.REPLY
    return note + (prompts.MENTIONED_EARLIER if session.typed(session.answer) else "")


def _plain(text: str) -> str:
    """The page shows plain text: drop markdown emphasis and invisible characters."""
    text = re.sub(r"[*`]", "", text)
    return "".join(c for c in text if unicodedata.category(c) != "Cf").strip()
