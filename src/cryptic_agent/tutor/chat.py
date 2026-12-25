"""The tutor: conversations, and what happens in one turn of the chat.

A Conversation goes on from clue to clue. The open clue is its Session; those before it are
kept, so that an answer the user never got stays secret. The model understands what the user
wants, reasons and does the talking. Code decides only what it can be certain of: whether the
parse is known (so which options to offer), whether a guess is the answer, which clue words to
highlight, which clue is open, and whether a reply gives an answer away or makes up a clue.

    open()     a new conversation, with a greeting and no clue
    turn()     a typed message or a suggested reply -> what to show in the chat

A typed message is read first (`_read`): one small model call says what the user wants as data,
such as another clue, a clue of their own, a hint or a guess. Code does that (`_Doing`), and
introduces a new clue itself; anything else gets its reply from a second call. So the model never
supplies a practice clue, and typed.py checks what the user typed before the Solver runs on it.

Knows nothing about the web: web.py is a thin layer over this. A turn is slow and blocking;
it opens its own lexicon connection, so turns of different conversations can run in different
threads. One conversation takes one turn at a time (`Conversation.lock`).
"""

import logging
import re
import threading
import time
import unicodedata
import uuid
from collections.abc import Callable, Collection, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from cryptic_agent.agent.charade import LINK_WORDS
from cryptic_agent.agent.solver import MAX_RESULT_CHARS, Solver, Step
from cryptic_agent.agent.tools import Tool, Toolbox
from cryptic_agent.agent.verify import Verdict, verify
from cryptic_agent.agent.worksheet import MECHANISMS, WORKSHEET_SCHEMA, Worksheet
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.llm.client import (
    Completion,
    Effort,
    InvalidToolCallError,
    LLMClient,
    LLMError,
    Message,
    RateLimitedError,
    StructuredOutputError,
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
    Chat,
    Event,
    Kind,
    MadeBy,
    Parse,
    Record,
    Store,
    StoreError,
)
from cryptic_agent.tutor.typed import (
    InvalidInputError,
    fill,
    is_one_of,
    outside,
    presented_clues,
    says_length,
)

logger = logging.getLogger(__name__)

MAX_ROUNDS = 4  # model calls that may use tools, per turn
MAX_TOKENS = 2500  # per call, hidden reasoning included
HISTORY = 8  # chat messages the model is sent again each turn (free tier: 8,000 tokens/min)
MAX_HISTORY_CHARS = 800  # of each of them
READ_BACK = 4  # messages before theirs that help to understand it
MAX_CLUE_CHARS = 200
MAX_LETTERS = 40
MAX_CONVERSATIONS = 50  # the oldest is dropped after this

Action = Literal[
    "start",
    "message",
    "practice",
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
    "practice": "Another clue",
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
TECHNIQUES = [m for m in MECHANISMS if m != "other"]  # what practice can be asked for
NO_LETTERS = ("double_definition", "cryptic_definition")  # no fodder, no indicator

THINKING = "thinking…"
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
}
SOLVING = "solving…"

GREETING = (
    "Hello! I help with cryptic crossword clues. Ask me for a practice clue, or type one of your "
    "own: the clue, how long the answer is and any letters you already have, all in one message."
)
PRACTICE_START = (
    "Here's one of mine, so I know exactly how it works. Have a go: type a guess, tell me your "
    "theory, or ask about any part below."
)
PRACTICE_AGAIN = (
    "Here's another one of mine. As before: a guess, a theory, or a question about any part."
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
NO_CLUE_OF_MINE = (
    "I shouldn't make up clues myself: they'd be unfair ones. I do have proper ones, though. "
    "Just say when you'd like one."
)
# Whatever the answer is, one of these doesn't contain it (PART is in the first).
FALLBACKS = (
    "I can't find a way to say that without giving the answer away. Try asking me about one "
    "part of the clue, or tell me what you've worked out so far.",
    "Sorry, my reply would have said too much. Which word looks like an instruction?",
)


@dataclass(frozen=True)
class Shown:
    """One message for the chat. notice: a fact from code. tutor: the model's words,
    `tentative` when nothing about the clue is proven. error: the model was unavailable."""

    kind: Literal["notice", "tutor", "error"]
    text: str
    tentative: bool = False


@dataclass
class Session:
    """One clue in a conversation."""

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
    said: list[str] = field(default_factory=list)  # all they typed since it was opened
    replies: list[str] = field(default_factory=list)  # everything the model was heard to say
    offered: set[str] = field(default_factory=set)  # words the user gave as their answer
    tried: set[str] = field(default_factory=set)  # answers the model has tested as a full parse
    solver_answer: str = ""  # what the solver found by itself
    made_by: MadeBy = "solver"  # who the parse came from
    touched: bool = False  # the user has done something, not only opened it
    revealed: bool = False  # finished because they were shown the answer
    hints: list[str] = field(default_factory=list)  # options used before the answer was out
    wrong_guesses: int = 0
    missed: set[str] = field(default_factory=set)  # wrong guesses counted this turn
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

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
        """What to suggest: only what this clue has, and only when it is certain."""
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
            "practice": self.practice,
            "words": self.clue.split(),
            "enumeration": self.enumeration,
            "lengths": enumeration_lengths(self.enumeration),
            "cells": self.cells(),
            "started": self.started,
            "known": self.known,
            "finished": self.finished,
            "highlights": {part: found[part] for part in found if part in self.shown},
        }


@dataclass
class Conversation:
    """One chat, with the clue that is open and those before it."""

    session: Session | None = None
    past: list[Session] = field(default_factory=list)
    history: list[Message] = field(default_factory=list)
    loose: list[str] = field(default_factory=list)  # typed while no clue was open
    new: bool = True  # nothing of it has been saved
    last_used: float = field(default_factory=time.monotonic)
    cost: int | None = None  # tokens of this turn's reply
    progress: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def said(self) -> list[str]:
        """What the user typed since the last clue was opened."""
        return self.session.said if self.session else self.loose

    @property
    def clues(self) -> list[Session]:
        return [*self.past, self.session] if self.session else self.past

    def unsolved(self) -> list[Session]:
        """Clues they left, whose answers they still don't know and haven't typed since."""
        out = {s.answer for s in self.clues if s.finished}
        now = [*self.said, self.session.clue if self.session else ""]
        return [
            s
            for s in self.past
            if not s.finished
            and s.answer not in out
            and not (s.answer and any(mentions(s.answer, text) for text in now))
        ]

    def gives_away(self, text: str) -> bool:
        """Would this reply tell an answer, of this clue or one they left?"""
        open_clue = [self.session] if self.session else []
        return any(s.gives_away(text) for s in [*open_clue, *self.unsolved()])

    def options(self) -> list[Action]:
        """The replies to suggest under the latest message."""
        offered = self.session.options() if self.session else []
        if self.session is None or self.session.finished:
            offered = ["practice", *offered]
        return offered

    def state(self) -> dict[str, Any]:
        """What the page may know: the clue for the display, and the suggested replies."""
        labels = LABELS if self.session else LABELS | {"practice": "Give me a practice clue"}
        return {
            "id": self.id,
            "clue": self.session.state() if self.session else None,
            "options": [{"id": o, "label": labels[o]} for o in self.options()],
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
    made_by: MadeBy
    touched: bool
    revealed: bool
    hints: list[str]
    wrong_guesses: int


class ConversationSnapshot(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    history: list[Message]
    loose: list[str] = []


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
    conversations: dict[str, Conversation] = field(default_factory=dict)
    adding: threading.Lock = field(default_factory=threading.Lock)
    store: Store | None = None  # None: conversations live in memory only
    warning: str = ""  # why nothing is being saved, for the page

    # --- conversations ---

    def open(self) -> tuple[Conversation, list[Shown]]:
        """A new conversation and its greeting. Saved from its first turn on."""
        chat = Conversation(history=[{"role": "assistant", "content": GREETING}])
        return self._add(chat), [Shown("tutor", GREETING)]

    def find(self, chat_id: str) -> Conversation | None:
        """An open conversation, or a saved one brought back. StoreError: can't look."""
        chat = self.conversations.get(chat_id)
        if not self.store:
            return chat
        if chat:
            if not chat.lock.locked() and self.store.pruned(chat_id):
                self.conversations.pop(chat_id, None)
                return None
            return chat
        saved = self.store.load(chat_id)
        if saved is None:
            return None
        try:
            kept = ConversationSnapshot.model_validate(saved.snapshot)
        except ValidationError as exc:  # saved by another version of the tutor
            logger.warning("can't restore conversation %s: %s", chat_id, exc)
            return None
        chat = Conversation(id=chat_id, new=False, **dict(kept))
        for session_id, snapshot in saved.sessions:
            if chat.session:
                chat.past.append(chat.session)
            try:
                fields = dict(Snapshot.model_validate(snapshot))
                chat.session = Session(id=session_id, **fields)
            except ValidationError as exc:  # another version's, or its chat was pruned
                logger.warning("can't restore session %s: %s", session_id, exc)
                chat.session = None
        return self._add(chat)

    def saving_warning(self) -> str:
        """What the page should say about saving; "" when all is well."""
        return NOT_SAVING if self.store and self.store.failed else self.warning

    def _add(self, chat: Conversation) -> Conversation:
        with self.adding:
            while len(self.conversations) >= MAX_CONVERSATIONS:
                idle = [c for c in self.conversations.values() if not c.lock.locked()]
                if not idle:
                    break
                self.conversations.pop(min(idle, key=lambda c: c.last_used).id, None)
            return self.conversations.setdefault(chat.id, chat)  # two loads: one wins

    def _save(self, chat: Conversation, events: list[Event]) -> None:
        if self.store:
            if chat.new:
                events = [_told(Shown("tutor", GREETING)), *events]
                chat.new = False
            self.store.save(_chat(chat), _record(chat.session) if chat.session else None, events)

    # --- changing the clue ---

    def practice(
        self, chat: Conversation, technique: str | None = None, *, typed: bool = False
    ) -> Session:
        """Open the next practice clue. InvalidInputError: none left for now.
        With a database, the clue it picks. Without, the first built-in one that is new to
        this conversation, or else the first one; never one solved since the server started."""
        nothing = NOTHING_LEFT
        if technique:
            nothing = (
                f"there is no practice clue of this kind ({technique}) left for now. There may be "
                "one of another kind."
            )
        now = chat.session.clue if chat.session else ""
        clues = practice_clues()
        if self.store:
            try:
                pick = self.store.next_practice(technique, now)
            except StoreError as exc:
                logger.warning("couldn't choose from the database: %s", exc)
            else:
                if pick is None:
                    raise InvalidInputError(nothing)
                return self._open(
                    chat,
                    Session(
                        pick.clue,
                        pick.enumeration,
                        practice=next(
                            (i for i, c in enumerate(clues) if c.clue == pick.clue), -pick.clue_id
                        ),
                        worksheet=pick.worksheet,
                        known=True,
                        started=True,
                        made_by=pick.made_by,
                    ),
                    typed=typed,
                )
        chats = list(self.conversations.values())
        solved = {s.clue for c in chats for s in c.clues if s.finished and not s.revealed}
        seen = {s.clue for s in chat.clues}
        left = [
            i
            for i, c in enumerate(clues)
            if c.clue not in {*solved, now}
            and (not technique or technique in {s.mechanism for s in c.worksheet.wordplay})
        ]
        if not left:
            raise InvalidInputError(nothing)
        number = next((i for i in left if clues[i].clue not in seen), left[0])
        chosen = clues[number]
        return self._open(
            chat,
            Session(
                chosen.clue,
                chosen.enumeration,
                practice=number,
                worksheet=chosen.worksheet,
                known=True,
                started=True,
                made_by="builtin",
            ),
            typed=typed,
        )

    def own_clue(
        self,
        chat: Conversation,
        clue: str,
        enumeration: str,
        pattern: str = "",
        letters: Sequence[tuple[int, str]] = (),
    ) -> Session:
        """Open a clue the user typed, not solved yet. InvalidInputError says what is missing
        or wrong with it. All of it must be in what they typed, however they put it."""
        clue, enumeration = " ".join(clue.split()), enumeration.strip()
        if pasted := re.search(r"\s*\(([\d\s,\-–]+)\)$", clue):  # "Senator arranged crime (7)"
            clue, enumeration = clue[: pasted.start()], enumeration or pasted[1]
        if not re.search(r"[A-Za-z]", clue) or len(clue) > MAX_CLUE_CHARS:
            raise InvalidInputError(f"the clue is missing, or over {MAX_CLUE_CHARS} characters.")
        rest = [outside(clue, text) for text in chat.said]
        typed_in = [i for i, text in enumerate(rest) if text is not None]
        again = chat.session is not None and outside(clue, chat.session.clue) is not None
        if not typed_in and not again:
            raise InvalidInputError(
                "the clue's words weren't found in what they typed. They need to type it again."
            )
        # A clue may come first and its length later, when asked for.
        since = typed_in[-1] if typed_in else 0
        others = [
            text if other is None else other
            for text, other in zip(chat.said[since:], rest[since:], strict=True)
        ]
        text = "\n".join(others)
        if not enumeration:
            raise InvalidInputError("they haven't said how long the answer is.")
        if not re.match(ENUMERATION, enumeration, re.ASCII):
            raise InvalidInputError("the length should look like 7, or 3,4 for two words.")
        enumeration = re.sub(r"[()\s]", "", enumeration)
        lengths = enumeration_lengths(enumeration)
        if min(lengths) < 1 or sum(lengths) > MAX_LETTERS:
            raise InvalidInputError(f"the answer should have between 1 and {MAX_LETTERS} letters.")
        if not says_length(enumeration, pattern, text):
            raise InvalidInputError("they haven't said how long the answer is.")
        known = fill("?" * sum(lengths), pattern, letters, text)
        return self._open(
            chat,
            Session(clue, enumeration, known if known.strip("?") else None, said=others),
            typed=True,
        )

    def _open(self, chat: Conversation, session: Session, *, typed: bool = False) -> Session:
        """Put this clue in place of the open one, which is left as it is. typed: the user's
        latest message asked for it."""
        if chat.session:
            if typed:  # these words were not about the clue they left
                chat.session.said.pop()
            self._save(chat, [])
            chat.past.append(chat.session)
        chat.session = session
        if self.store:
            self.store.start(_chat(chat), _record(session))
        return session

    # --- one turn ---

    def turn(self, chat: Conversation, action: Action, text: str = "") -> list[Shown]:
        """Do what the user asked and return the messages to show. The caller holds
        `chat.lock`. InvalidInputError: that action isn't available now."""
        text = text.strip()
        if action == "message":
            if not text:
                raise InvalidInputError("Please type something first.")
        elif action not in chat.options():
            raise InvalidInputError("That isn't available right now.")

        chat.last_used = time.monotonic()
        chat.cost = None
        session = chat.session
        was_known = session is not None and session.known
        if session:
            session.missed.clear()
        self._save(chat, [_asked(chat, action, text)])
        messages: list[Shown] = []
        chat.progress = SOLVING if action == "start" else THINKING
        try:
            with closing(Lexicon(self.lexicon_path)) as lexicon:
                self._act(chat, action, text, lexicon, messages)
        except RateLimitedError as exc:
            logger.warning("out of quota: %s", exc)
            messages.append(Shown("error", OUT_OF_QUOTA))
        except LLMError as exc:
            logger.warning("the model failed: %s", exc)
            messages.append(Shown("error", TROUBLE))
        finally:
            chat.progress = ""
        proven = session is not None and session.known and not was_known
        if session and session is chat.session and proven and action != "start":
            messages.append(Shown("notice", UNLOCKED))
            if session.answer in session.offered:
                session.finish()
        self._save(chat, [_told(m, chat.cost) for m in messages])
        return messages

    def _act(
        self,
        chat: Conversation,
        action: Action,
        text: str,
        lexicon: Lexicon,
        messages: list[Shown],
    ) -> None:
        def notice(fact: str) -> None:
            messages.append(Shown("notice", fact))

        def toolbox() -> Toolbox:
            return Toolbox(self.dictionary, lexicon, self.exclude_urls)

        def tutor(said: str, instruction: str, look_up: bool = False) -> None:
            tools = toolbox() if look_up else None
            messages.append(self._reply(chat, said, instruction, tools))

        def canned(said: str, reply: str) -> None:
            messages.append(Shown("tutor", reply))
            _remember(chat, said, reply)

        session = chat.session
        if action == "message":
            chat.said.append(text)
            if (
                session
                and session.answer
                and not session.finished
                and normalize_answer(text) == session.answer
            ):  # nothing but the answer: comparing words needs no model
                outcome, fact = _judge(session, session.answer)
                notice(fact)
                tutor(text, prompts.guess_note(outcome, session.answer))
                session.recapped = True
            else:
                self._do(chat, text, notice, tutor, canned, lexicon)
        elif action == "practice":
            try:
                self.practice(chat)
            except InvalidInputError as exc:
                canned(LABELS[action], str(exc))
            else:
                canned(LABELS[action], PRACTICE_AGAIN if chat.past else PRACTICE_START)
        elif session and action == "start":
            canned(LABELS[action], self._solve(chat, lexicon))
        elif session:
            instruction = _show(session, action, notice)
            tutor(LABELS[action], instruction, look_up=action == "thoughts")
            _shown(session, action, messages[-1].text)

    def _do(
        self,
        chat: Conversation,
        text: str,
        notice: Callable[[str], None],
        tutor: Callable[[str, str, bool], None],
        canned: Callable[[str, str], None],
        lexicon: Lexicon,
    ) -> None:
        """Find out what a typed message wants, do that, and reply."""
        session = chat.session
        doing = _Doing(self, chat, text, notice)
        for step in self._read(chat, text):
            if not doing.opened:  # the rest was about the clue before
                doing.run(step)
        about_clue = session is not None and not doing.elsewhere
        if session and about_clue:  # moving on, say, isn't playing it
            session.touched = True
        if doing.opened and chat.session:
            # Not left to the model: seen live, it introduced a clue that it had made up.
            again = PRACTICE_AGAIN if chat.past else PRACTICE_START
            canned(text, again if chat.session.started else self._solve(chat, lexicon))
            return
        look_up = chat.session is not None and (doing.look_up or not doing.then)
        tutor(text, "\n".join(doing.then) or _instruction(session, text), look_up)
        if chat.session:
            for action in doing.shown:
                _shown(chat.session, action, chat.history[-1]["content"])

    def _read(self, chat: Conversation, text: str) -> list["Want"]:
        """What the message asks for, as steps for `_Doing`. [] when it is just talk."""
        session = chat.session
        wants = ["practice_clue", "own_clue", "progress", "talk"]
        parts = session.options() if session else []
        if session and not session.finished:
            wants += ["submit_guess", "known_letters"]
        if parts:
            wants.append("show_part")
        clue = "No clue is open."
        if session:
            state = "finished" if session.finished else "not finished"
            clue = f"Open clue ({state}): {session.clue} ({session.enumeration})"
        messages: list[Message] = [
            {"role": "system", "content": f"{prompts.READ}\n\n{clue}"},
            *chat.history[-READ_BACK:],
            {"role": "user", "content": text},
        ]
        try:
            reply = self.llm.complete(
                messages,
                json_schema=prompts.read_schema(wants, [*parts], TECHNIQUES),
                max_tokens=MAX_TOKENS,
                effort="low",
            )
            steps = Reading.model_validate_json(reply.content).steps
        except (StructuredOutputError, ValidationError) as exc:
            logger.warning("couldn't read the message, so just replying: %s", exc)
            return []
        chat.cost = reply.usage.total_tokens
        logger.info("read: %d tokens, %s", chat.cost, [s.want for s in steps])
        return [s for s in steps if s.want in wants]

    def _solve(self, chat: Conversation, lexicon: Lexicon) -> str:
        """Work out the open clue, unless its parse is known, and say how that went."""
        session = chat.session
        assert session is not None
        opening = PRACTICE_START
        if not session.known:

            def progress(step: Step) -> None:
                chat.progress = PROGRESS.get(step.tool, SOLVING)
                if step.kind == "tool":
                    self._log_tool(chat, step.tool, step.arguments, step.result)

            chat.progress = SOLVING
            # Its own toolbox: the tutor's tools are not the solver's.
            toolbox = Toolbox(self.dictionary, lexicon, self.exclude_urls)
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
        return opening

    # --- talking to the model ---

    def _reply(
        self, chat: Conversation, said: str, instruction: str, toolbox: Toolbox | None
    ) -> Shown:
        """The model's reply, after any lookups, checked before anyone sees it."""
        began, tokens = time.monotonic(), 0
        session = chat.session

        def told(instruction: str) -> Message:
            unproven = session is not None and not session.known
            text = instruction + ("\n" + prompts.UNPROVEN if unproven else "")
            return {"role": "system", "content": text}

        messages: list[Message] = [
            {},  # what it knows of the clue: filled in before each call, as verify changes it
            *chat.history[-HISTORY:],
            {"role": "user", "content": said},
            told(instruction),
        ]

        def ask(specs: list[dict[str, Any]] | None = None) -> Completion:
            nonlocal tokens
            messages[0] = {"role": "system", "content": _system(chat)}
            # Explaining a known part is easy; judging their idea or an unknown parse is not.
            hard = session is not None and (toolbox is not None or not session.known)
            effort: Effort = "medium" if hard else "low"
            reply = self.llm.complete(messages, tools=specs, max_tokens=MAX_TOKENS, effort=effort)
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
        if toolbox is not None and session:
            self._add_verify(session, toolbox)
            text = self._use_tools(chat, messages, toolbox, ask)
        text = text or words()
        if problem := self._problem(chat, text):
            logger.info("asking for another wording: %s", problem.splitlines()[0])
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "system", "content": problem})
            text = words()
            if problem := self._problem(chat, text):
                logger.warning("the second wording was no better: showing the fallback")
                safe = FALLBACKS if problem == prompts.REWORD else (NO_CLUE_OF_MINE, *FALLBACKS)
                text = next((f for f in safe if not chat.gives_away(f)), FALLBACKS[-1])
        if session:
            session.replies.append(text)
        chat.cost = (chat.cost or 0) + tokens
        logger.info("turn: %d tokens, %.1fs", tokens, time.monotonic() - began)
        _remember(chat, said, text)
        return Shown("tutor", text, tentative=session is not None and not session.known)

    def _problem(self, chat: Conversation, text: str) -> str:
        """What the model must put right before this reply can be shown; "" if nothing."""
        if chat.gives_away(text):
            return prompts.REWORD
        clues = [s.clue for s in chat.clues] + [c.clue for c in practice_clues()]
        typed = [*chat.loose, *(text for s in chat.clues for text in s.said)]
        for presented in presented_clues(text):
            if not is_one_of(presented, clues, typed) and not (
                self.store and self.store.has_clue(presented)
            ):
                return prompts.NOT_A_CLUE
        return ""

    def _use_tools(
        self,
        chat: Conversation,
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
                chat.progress = PROGRESS.get(call.name, THINKING)
                result = toolbox.run(call.name, call.arguments)[:MAX_RESULT_CHARS]
                self._log_tool(chat, call.name, call.arguments, result)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
            chat.progress = THINKING
        messages.append({"role": "system", "content": prompts.IN_WORDS})
        return ""

    def _log_tool(
        self, chat: Conversation, tool: str, arguments: dict[str, Any], result: str
    ) -> None:
        if self.store:
            payload = {"tool": tool, "arguments": arguments, "result": result[:MAX_RESULT_CHARS]}
            self.store.log(
                chat.id, chat.session.id if chat.session else None, Event("tool", payload)
            )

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


class Placed(BaseModel):
    position: int
    letter: str


class Want(BaseModel):
    """One thing a message asks for. Every field but the first is empty when it has no use."""

    want: str
    technique: str = ""
    part: str = ""
    word: str = ""
    clue: str = ""
    length: str = ""
    pattern: str = ""
    letters: list[Placed] = []


class Reading(BaseModel):
    steps: list[Want]


class _Doing:
    """Does what a message asked for, and collects how to reply to it.

    `then`: what the reply is to say. `opened`: another clue is open, which code introduces.
    `shown`: the options they were given. `elsewhere`: it was about something other than the
    open clue. `look_up`: the reply may need the lookup tools.
    """

    def __init__(
        self, tutor: Tutor, chat: Conversation, message: str, notice: Callable[[str], None]
    ) -> None:
        self.tutor, self.chat, self.message, self.notice = tutor, chat, message, notice
        self.then: list[str] = []
        self.shown: list[Action] = []
        self.opened = self.elsewhere = self.look_up = False

    def run(self, step: Want) -> None:
        """One step of a reading."""
        does: dict[str, Callable[[Want], str]] = {
            "practice_clue": self.practice_clue,
            "own_clue": self.own_clue,
            "known_letters": self.known_letters,
            "show_part": self.show_part,
            "submit_guess": self.submit_guess,
            "progress": self.progress,
        }
        if step.want not in does:
            return  # just talk
        try:
            note = does[step.want](step)
        except InvalidInputError as exc:
            note = prompts.PROBLEM.format(problem=exc)
        if note:
            self.then.append(note)
        self.tutor._log_tool(self.chat, step.want, step.model_dump(exclude_defaults=True), note)

    def practice_clue(self, step: Want) -> str:
        self.elsewhere = True
        self.tutor.practice(self.chat, step.technique or None, typed=True)
        self.opened = True
        return ""

    def own_clue(self, step: Want) -> str:
        self.elsewhere = True
        now = self.chat.session
        same = now is not None and normalize_phrase(step.clue) == normalize_phrase(now.clue)
        if same and now and re.sub(r"[()\s]", "", step.length) in ("", now.enumeration):
            raise InvalidInputError("that clue is open already.")
        letters = [(p.position, p.letter) for p in step.letters]
        self.tutor.own_clue(self.chat, step.clue, step.length, step.pattern, letters)
        self.opened = True
        return ""

    def known_letters(self, step: Want) -> str:
        session = self._session()
        size = sum(enumeration_lengths(session.enumeration))
        filled = fill(
            session.pattern or "?" * size,
            step.pattern,
            [(p.position, p.letter) for p in step.letters],
            "\n".join(session.said),
        )
        session.pattern = filled if filled.strip("?") else None
        clash = [
            f"letter {i}"
            for i, (theirs, ours) in enumerate(zip(filled, session.answer, strict=False), 1)
            if theirs not in ("?", ours)
        ]
        if clash and session.known:
            return prompts.LETTERS_CLASH.format(places=", ".join(clash))
        self.look_up = not session.known
        if clash:  # a rough parse that doesn't fit is no best guess to show
            session.worksheet = session.verdict = None
            return prompts.LETTERS_AGAINST_GUESS
        return prompts.LETTERS_IN

    def show_part(self, step: Want) -> str:
        session = self._session()
        part = next((o for o in session.options() if o == step.part), None)
        if part is None:
            raise InvalidInputError(f"this clue has no {step.part or 'such part'} to show.")
        if part == "start":
            self.opened = True  # as if it had just been typed: it is solved next
            return ""
        self.shown.append(part)
        self.look_up = part == "thoughts"  # those are worth testing first
        return _show(session, part, self.notice)

    def submit_guess(self, step: Want) -> str:
        """Understanding that it is a guess was the model's job, comparing words is code's. Only
        a word in this very message counts, so the model can't guess for them."""
        session, guess = self._session(), normalize_answer(step.word)
        if session.finished or not mentions(guess, self.message):
            return ""
        outcome, fact = _judge(session, guess)
        if fact:
            self.notice(fact)
        if session.finished:
            self.shown.append("recap")
        else:
            self.look_up = True
        return prompts.guess_note(outcome, guess)

    def progress(self, step: Want) -> str:
        self.elsewhere = True
        store = self.tutor.store
        if store is None:
            raise InvalidInputError("nothing is being saved at the moment, so nothing is counted.")
        try:
            rows = store.struggles()
        except StoreError:
            raise InvalidInputError("the counts can't be reached just now.") from None
        counts = [
            f"{r.technique}: played {r.played}, solved without help {r.alone}, "
            + (f"needed the indicator {r.needed}, " if r.indicated else "")
            + f"revealed {r.revealed}"
            for r in rows
        ]
        return prompts.PROGRESS_NOTE.format(counts="; ".join(counts) or "none yet")

    def _session(self) -> Session:
        assert self.chat.session is not None  # these steps are only offered with a clue open
        return self.chat.session


def _show(session: Session, action: Action, notice: Callable[[str], None]) -> str:
    """Give them the option they asked for, by tapping or typing. Returns how to explain it."""
    session.touched = True
    if action in HINTS and not session.finished and action not in session.hints:
        session.hints.append(action)
    if action in ("reveal", "best_guess", "recap"):
        if action == "reveal":
            notice(f"The answer is {session.answer}.")
        elif action == "best_guess":
            notice(f"My best guess is {session.answer}. It fits, but I can't prove it.")
        session.revealed = session.revealed or action != "recap"
        session.finish()
        return prompts.recap(session.answer, known=session.known)
    if action == "letter":
        position = session.cells().index("")
        letter = session.answer[position]
        session.given.add(position)
        notice(f"Letter {position + 1} is {letter}.")
        return prompts.ASKED["letter"].format(position=position + 1, letter=letter)
    session.shown.update(SHOWS.get(action, ()))
    return prompts.ASKED[action]


def _shown(session: Session, action: Action, reply: str) -> None:
    """The explanation went out: that option isn't offered again."""
    if action == "thoughts":
        session.thoughts_given = reply not in FALLBACKS
    elif session.finished and action in ("reveal", "best_guess", "recap"):
        session.recapped = True


def _remember(chat: Conversation, said: str, reply: str) -> None:
    chat.history += [
        {"role": "user", "content": said[:MAX_HISTORY_CHARS]},
        {"role": "assistant", "content": reply[:MAX_HISTORY_CHARS]},
    ]
    del chat.history[:-HISTORY]


def _chat(chat: Conversation) -> Chat:
    snapshot = ConversationSnapshot.model_validate(chat).model_dump(mode="json")
    return Chat(id=chat.id, snapshot=snapshot)


def _told(message: Shown, cost: int | None = None) -> Event:
    payload = {"from": message.kind, "text": message.text, "tentative": message.tentative}
    return Event("message", payload, cost if message.kind == "tutor" else None)


def _asked(chat: Conversation, action: Action, text: str) -> Event:
    """What the user did, as their side of the chat shows it."""
    kind: Kind = "message" if action == "message" else "tap"
    if action in ("reveal", "best_guess"):
        kind = "reveal"
    label = next((o["label"] for o in chat.state()["options"] if o["id"] == action), "")
    return Event(kind, {"from": "user", "text": text or label, "action": action})


def _judge(session: Session, guess: str) -> tuple[prompts.Outcome, str]:
    """Compare a word offered as the answer with ours, and mark the clue solved if it is.
    Returns the outcome and what to tell the user as a fact, if anything is certain."""
    session.touched = True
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


def _has_piece(piece: str, text: str) -> bool:
    """Whether a text names these letters: 'butter', BUTTER, or R but not just any r."""
    if len(piece) == 1 or piece.lower() in LINK_WORDS:
        return re.search(rf"\b{piece}\b|['‘“\"]{piece.lower()}['’”\"]", text) is not None
    return f" {piece.lower()} " in f" {normalize_phrase(text)} "


def _instruction(session: Session | None, text: str) -> str:
    """The instruction for a message that is just talk, with what code knows about it."""
    if session is None or session.finished or not session.answer:
        return prompts.REPLY
    if mentions(session.answer, text):
        return prompts.HAS_ANSWER
    note = prompts.NO_ANSWER if session.known else prompts.REPLY
    return note + (prompts.MENTIONED_EARLIER if session.typed(session.answer) else "")


def _system(chat: Conversation) -> str:
    """What the model knows right now: the open clue, and which ones they left."""
    session = chat.session
    if session is None:
        text = f"{prompts.TUTOR}\n\n{prompts.NO_CLUE}"
    else:
        text = prompts.system_prompt(
            session.clue,
            session.enumeration,
            session.pattern,
            session.worksheet,
            session.verdict,
            known=session.known,
            secret=not session.finished,
        )
    if left := chat.unsolved()[-3:]:
        clues = "; ".join(f"{s.clue} ({s.enumeration})" for s in left)
        text += "\n\n" + prompts.LEFT.format(clues=clues)
    return text


def _plain(text: str) -> str:
    """The page shows plain text: drop markdown emphasis and invisible characters."""
    text = re.sub(r"[*`]", "", text)
    return "".join(c for c in text if unicodedata.category(c) != "Cf").strip()
