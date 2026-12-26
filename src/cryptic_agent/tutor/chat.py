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

import json
import logging
import re
import threading
import time
import unicodedata
import uuid
from collections.abc import Callable, Collection, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from cryptic_agent.agent.charade import LINK_WORDS
from cryptic_agent.agent.solver import (
    MAX_RESULT_CHARS,
    REPEATED_CALL_NOTE,
    Solver,
    Step,
    shorten_results,
)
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
    RequestTooLargeError,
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
from cryptic_agent.tutor.practice import PracticeClue, practice_clues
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
    as_enumeration,
    fill,
    is_one_of,
    outside,
    presented_clues,
    says_length,
    split_length,
    typed_clue,
)

logger = logging.getLogger(__name__)

MAX_ROUNDS = 8  # model calls that may use tools, per turn
MAX_TOKENS = 2500  # per call, hidden reasoning included
HISTORY = 8  # chat messages the model is sent again each turn (free tier: 8,000 tokens/min)
MAX_HISTORY_CHARS = 800  # of each of them
READ_BACK = 4  # messages before theirs that help to understand it
MAX_CLUE_CHARS = 200
MAX_LETTERS = 40
MEMORY = timedelta(days=89)  # the shortest 3 months, after which chats are deleted
MAX_LOOSE = 4  # messages kept from before the first clue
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
ANSWERS: tuple[Action, ...] = ("reveal", "best_guess")  # they end the clue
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
INTERNAL_NAME = re.compile(r"[a-z]{3,}_[a-z]{3,}")  # verify_parse, but not the gaps in t_e_s_n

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
REOPENED = "Here's that clue again, as you left it. Carry on whenever you like."
SHALL_I = "Shall I show you the answer?"
NOT_ALL = (
    "I haven't done everything you asked in that message, so please ask me for the rest again."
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
LOST = "Sorry, I lost my thread there. Could you put that to me another way?"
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
    unexplained: int | None = None  # position of a letter whose explanation never came
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    @property
    def answer(self) -> str:
        return normalize_answer(self.worksheet.answer) if self.worksheet else ""

    @property
    def ruled_out(self) -> bool:
        """An unproven answer that the letters they have don't fit. It is kept, and kept secret:
        a letter can be corrected."""
        return not self.known and bool(self.clashes())

    def clashes(self) -> list[int]:
        """The places, from 1, where their letters differ from our answer."""
        pairs = zip(self.pattern or "", self.answer, strict=False)
        return [i for i, (theirs, ours) in enumerate(pairs, 1) if theirs not in ("?", ours)]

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

    def tells_remainder(self, text: str) -> bool:
        """Does this reply name what is left when letters come off the answer (LOUD, when it is
        CLOUD)? It all but gives the answer, unless the clue prints it or they typed it."""
        if self.finished or not self.known or not self.verdict or self.typed(self.answer):
            return False
        capitals = " ".join(re.findall(r"\b[A-Z]+\b", text))
        return any(
            # "are" is a word any reply may use, so it counts only in capitals or quotes.
            _has_piece(left, text) or leaks(left, capitals, self.clue)
            if left.lower() in LINK_WORDS
            else leaks(left, text, self.clue)
            for left in self.verdict.remainders
            if len(left) > 1 and not self.typed(left) and not mentions(left, self.clue)
        )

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
                "best_guess": self.worksheet is not None
                and not self.finished
                and not self.ruled_out,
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
            "session": self.id,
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
    loose: list[str] = field(default_factory=list)  # typed while no clue was open; not saved
    since: datetime | None = None  # nothing in `history` is older than this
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
        public: list[str] = []  # a finished clue can be recapped, whatever its parse contains
        if self.session and self.session.finished and self.session.worksheet:
            steps = self.session.worksheet.wordplay
            public = [self.session.answer, *(t for s in steps for t in (s.fodder, s.produces))]
        return [
            s
            for s in self.past
            if not s.finished
            and s.answer not in out
            and not (s.answer and any(mentions(s.answer, text) for text in now))
            and not any(s.gives_away(text) for text in public)
        ]

    def gives_away(self, text: str) -> bool:
        """Would this reply tell an answer, of this clue or one they left, or all but tell
        this one's?"""
        open_clue = [self.session] if self.session else []
        # Not in Session.gives_away: unsolved() reads that as a secret that is already out.
        if self.session and self.session.tells_remainder(text):
            return True
        return any(s.gives_away(text) for s in [*open_clue, *self.unsolved()])

    def options(self) -> list[Action]:
        """The replies to suggest under the latest message."""
        offered = self.session.options() if self.session else []
        if self.session is None or self.session.finished:
            offered = ["practice", *offered]
        if self.asked_to_show():  # the button that answers the question comes first
            offered.sort(key=lambda o: o not in ANSWERS)
        return offered

    def asked_to_show(self) -> bool:
        """Was the tutor's last message the question whether to show the answer?"""
        return bool(self.history) and self.history[-1].get("content") == SHALL_I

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
    since: datetime | None = None
    open: str | None = None  # the open clue's session: not the newest, when one was reopened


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
        chat = Conversation(id=chat_id, new=False, history=kept.history, since=kept.since)
        last = kept.open or (saved.sessions[-1][0] if saved.sessions else None)
        for session_id, snapshot in saved.sessions:
            try:
                fields = dict(Snapshot.model_validate(snapshot))
            except ValidationError as exc:  # another version's, or its chat was pruned
                logger.warning("can't restore session %s: %s", session_id, exc)
                continue
            session = Session(id=session_id, **fields)
            if session_id == last:
                chat.session = session
            else:
                chat.past.append(session)
        if chat.session is None:
            chat.loose = [str(m["content"]) for m in chat.history if m["role"] == "user"]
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
            now = self.store.now()
            if chat.since is None or chat.since < now - MEMORY:
                if chat.since:  # what was said that long ago is forgotten, clue or no clue
                    chat.history.clear()
                    chat.loose.clear()
                chat.since = now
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
        return self._open(chat, _practising(number, clues[number]), typed=typed)

    def own_clue(
        self,
        chat: Conversation,
        clue: str,
        enumeration: str,
        pattern: str = "",
        letters: Sequence[tuple[int, str]] = (),
    ) -> Session:
        """Open a clue the user typed, not solved yet, or go back to it if they left it earlier.
        InvalidInputError says what is missing or wrong with it. All of it must be in what they
        typed, however they put it."""
        clue, pasted = split_length(clue)  # "Senator arranged crime (7)"
        enumeration = as_enumeration(enumeration) or pasted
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
        # The length and letters may also have come just before it.
        before = chat.said[since - 1 : since] if typed_in and since else []
        text = "\n".join([*before, *others])
        earlier = self._earlier(chat, clue, enumeration)
        if earlier:
            blank = "?" * len(earlier.cells())
            known = fill(earlier.pattern or blank, pattern, letters, text)
            earlier.pattern = known if known.strip("?") else None
            earlier.said += others
            return self._open(chat, earlier, typed=True)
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

    def _earlier(self, chat: Conversation, clue: str, enumeration: str) -> Session | None:
        """This clue as they left it, or as one of the built-in practice clues."""

        def same(text: str, length: str) -> bool:
            return normalize_phrase(text) == normalize_phrase(clue) and enumeration in ("", length)

        left = [s for s in chat.past if same(s.clue, s.enumeration)]
        if left:
            return left[-1]
        clues = enumerate(practice_clues())
        return next((_practising(i, c) for i, c in clues if same(c.clue, c.enumeration)), None)

    def _open(self, chat: Conversation, session: Session, *, typed: bool = False) -> Session:
        """Put this clue in place of the open one, which is left as it is. typed: the user's
        latest message asked for it."""
        if chat.session:
            if typed:  # these words were not about the clue they left
                chat.session.said.pop()
            self._save(chat, [])
            chat.past.append(chat.session)
        chat.past = [s for s in chat.past if s is not session]
        chat.session = session
        chat.loose.clear()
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
            del chat.loose[:-MAX_LOOSE]
            if (
                session
                and session.answer
                and not session.finished
                and not session.ruled_out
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
        doing.run_all(self._read(chat, text))
        about_clue = session is not None and not doing.elsewhere
        if session and about_clue:  # moving on, say, isn't playing it
            session.touched = True
        if doing.opened and chat.session:
            # Not left to the model: seen live, it introduced a clue that it had made up.
            again = PRACTICE_AGAIN if chat.past else PRACTICE_START
            intro = REOPENED if doing.reopened else again
            if not chat.session.started:
                intro = self._solve(chat, lexicon)
            canned(text, f"{intro} {NOT_ALL}" if doing.undone else intro)
            return
        if doing.ask and not doing.then:
            canned(text, SHALL_I)
            return
        look_up = chat.session is not None and (doing.look_up or not doing.then)
        tutor(text, "\n".join(doing.then) or _instruction(session, text), look_up)
        if doing.ask:
            canned("", SHALL_I)
        if chat.session:
            for action in doing.shown:
                _shown(chat.session, action, chat.history[-1]["content"])

    def _read(self, chat: Conversation, text: str) -> list["Want"]:
        """What the message asks for, as steps for `_Doing`. [] when it is just talk. A clue typed
        with its length is opened whatever the model says."""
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
        if parts:  # seen live: a part named above that this clue lacks made the call fail
            clue += f"\nParts it has now: {', '.join(parts)}."
        messages: list[Message] = [
            {"role": "system", "content": f"{clue}\n\n{prompts.READ}"},
            *chat.history[-READ_BACK:],
            {"role": "user", "content": text},
        ]
        steps: list[Want] = []
        try:
            reply = self.llm.complete(
                messages,
                json_schema=prompts.read_schema(wants, [*parts], TECHNIQUES),
                max_tokens=MAX_TOKENS,
                effort="low",
            )
            steps = Reading.model_validate_json(reply.content).steps
        except (StructuredOutputError, ValidationError) as exc:
            logger.warning("couldn't read the message, so going by its words: %s", exc)
        else:
            chat.cost = reply.usage.total_tokens
            logger.info("read: %d tokens, %s", chat.cost, [s.want for s in steps])
        opening = any(s.want == "own_clue" for s in steps)
        if not opening and (found := next((s for s in steps if _is_own(s, session, text)), None)):
            found.want, opening = "own_clue", True
        if not any(_opens(s, chat.said, text) for s in steps):
            steps = _with_typed_clue(steps, session, text)
            opening = any(s.want == "own_clue" for s in steps)
        # A part without a name is no request for one.
        steps = [s for s in steps if s.want != "show_part" or s.part]
        # A clue in the same message can have letters, even with none open now.
        return [s for s in steps if s.want in wants or (opening and s.want == "known_letters")]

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
                first = {prompts.NOT_A_CLUE: (NO_CLUE_OF_MINE,), prompts.NAMES_A_TOOL: (LOST,)}
                safe = (*first.get(problem, ()), *FALLBACKS)
                text = next((f for f in safe if not chat.gives_away(f)), FALLBACKS[-1])
        if session:
            session.replies.append(text)
        chat.cost = (chat.cost or 0) + tokens
        logger.info("turn: %d tokens, %.1fs", tokens, time.monotonic() - began)
        _remember(chat, said, text)
        return Shown("tutor", text, tentative=session is not None and not session.known)

    def _problem(self, chat: Conversation, text: str) -> str:
        """What the model must put right before this reply can be shown; "" if nothing."""
        if chat.session and chat.session.tells_remainder(text):
            return prompts.REWORD_REMAINDER
        if chat.gives_away(text):
            return prompts.REWORD
        if INTERNAL_NAME.search(text):
            return prompts.NAMES_A_TOOL
        clues = [s.clue for s in chat.clues] + [c.clue for c in practice_clues()]
        typed = [*chat.loose, *(text for s in chat.clues for text in s.said)]
        # Typed before the first clue, and still talked about.
        typed += [str(m["content"]) for m in chat.history if m["role"] == "user"]
        answers = {s.answer for s in chat.clues if s.answer}
        for presented in presented_clues(text, answers):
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
        """Let the model call tools until it answers in words; "" if it never does. The same call
        again isn't run, unless it is verify_parse and the session has changed since."""
        messages[-1]["content"] += "\n" + prompts.ROUNDS.format(rounds=MAX_ROUNDS)
        asked: dict[tuple[str, str], Snapshot | None] = {}

        def seen(tool: str) -> Snapshot | None:
            changes = tool == "verify_parse" and chat.session
            return Snapshot.model_validate(chat.session) if changes else None

        for _ in range(MAX_ROUNDS):
            try:
                reply = ask(toolbox.specs())
            except InvalidToolCallError:
                messages.append({"role": "user", "content": "Use only the tools provided."})
                continue
            except RequestTooLargeError as exc:  # over the per-minute limit: waiting won't help
                logger.warning("too large, so asking for a reply without tools: %s", exc)
                shorten_results(messages)
                break
            if not reply.tool_calls:
                return _plain(reply.content)
            messages.append(reply.as_message())
            for call in reply.tool_calls:
                chat.progress = PROGRESS.get(call.name, THINKING)
                question = (call.name, json.dumps(call.arguments, sort_keys=True))
                if question in asked and asked[question] == seen(call.name):
                    result = json.dumps({"note": REPEATED_CALL_NOTE})
                else:
                    result = toolbox.run(call.name, call.arguments)[:MAX_RESULT_CHARS]
                    asked[question] = seen(call.name)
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
            elif verdict.status == "pencilled" and (session.worksheet is None or session.ruled_out):
                # There was nothing to show: now there is a best guess the user can ask for.
                session.tried.add(session.answer)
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


def _is_own(step: Want, session: Session | None, text: str) -> bool:
    """Whether a step, whatever it is called, holds a clue of their own: typed in this message
    with its length. Seen live: a typed clue was read as show_part, and then solved out loud.
    Sharing a word with the open clue may just be talk about that one, so it doesn't count."""
    clue, pasted = split_length(step.clue)
    length, rest = as_enumeration(step.length) or pasted, outside(clue, text)
    if rest is None or not re.match(ENUMERATION, length, re.ASCII):
        return False
    return not _shares_words(clue, session) and says_length(length, step.pattern, rest)


def _shares_words(clue: str, session: Session | None) -> bool:
    now = {*normalize_phrase(session.clue).split()} if session else set()
    return bool(now & {*normalize_phrase(clue).split()} - LINK_WORDS)


def _opens(step: Want, said: Sequence[str], text: str) -> bool:
    """Whether this step can open a clue: one of ours, or one they did type. Without a length,
    a clue in this very message can't, but one from an earlier message may be a clue they left."""
    if step.want != "own_clue":
        return step.want == "practice_clue"
    clue, pasted = split_length(step.clue)
    if outside(clue, text) is not None:
        return bool(as_enumeration(step.length) or pasted)
    return any(outside(clue, earlier) is not None for earlier in said)


def _with_typed_clue(steps: list[Want], session: Session | None, text: str) -> list[Want]:
    """The steps, with one that opens the clue in this message, if code can see one there.
    Seen live: a clue and its length were read as just talk, and then solved out loud."""
    guesses = [s for s in steps if s.want == "submit_guess"]
    about = [session.answer, *(normalize_phrase(s.word) for s in guesses)] if session else None
    found = typed_clue(text, about)
    if not found:
        return steps
    before, clue, length, after = found
    lengths = enumeration_lengths(length)
    if _shares_words(clue, session) or not 0 < sum(lengths) <= MAX_LETTERS:  # "(2024)"
        return steps
    own = next((s for s in steps if s.want == "own_clue"), Want(want="own_clue"))
    own.clue, own.length = clue, length
    if re.fullmatch(r"[\d ]*", normalize_phrase(before + after)):
        return [own]  # nothing else was typed, so nothing else was asked for
    first = [s for s in guesses if mentions(normalize_answer(s.word), before)]
    return [*first, own, *(s for s in steps if s is not own and s not in first)]


class Reading(BaseModel):
    steps: list[Want]


class _Doing:
    """Does what a message asked for, and collects how to reply to it.

    `then`: what the reply is to say. `opened`: another clue is open, which code introduces.
    `reopened`: it is one they left earlier. `undone`: something they asked for got no reply, if
    a clue was opened. `ask`: they seem to want the answer, so ask whether to show it. `shown`: the
    options they were given. `elsewhere`: it was about something other than the open clue.
    `look_up`: the reply may need the lookup tools.
    """

    def __init__(
        self, tutor: Tutor, chat: Conversation, message: str, notice: Callable[[str], None]
    ) -> None:
        self.tutor, self.chat, self.message, self.notice = tutor, chat, message, notice
        self.then: list[str] = []
        self.shown: list[Action] = []
        self.opened = self.reopened = self.undone = self.ask = False
        self.elsewhere = self.look_up = False
        self.own = False  # they typed a clue: what follows is about that one

    def run_all(self, steps: list[Want]) -> None:
        """In order, but what needs explaining waits: opening a clue takes up the whole reply.
        So a hint for the clue they leave is neither given nor counted."""
        opening = any(s.want in ("practice_clue", "own_clue") for s in steps)
        steps = sorted(steps, key=lambda s: opening and s.want in ("show_part", "progress"))
        for step in steps:
            letters = self.own and step.want == "known_letters"
            if self.own and not self.opened and step.want in ("known_letters", "submit_guess"):
                continue  # about the clue they typed, which isn't open yet
            if not self.opened or letters:
                self.run(step)
            elif step.want != "talk":
                self.undone = True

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
            self.undone = True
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
        if same and now and as_enumeration(step.length) in ("", now.enumeration):
            raise InvalidInputError("that clue is open already.")
        self.own = True
        letters = [(p.position, p.letter) for p in step.letters]
        left = list(self.chat.past)
        opened = self.tutor.own_clue(self.chat, step.clue, step.length, step.pattern, letters)
        self.opened, self.reopened = True, any(s is opened for s in left)
        return ""

    def known_letters(self, step: Want) -> str:
        session = self.chat.session
        if session is None or session.finished:
            raise InvalidInputError("no clue is open for those letters.")
        size = sum(enumeration_lengths(session.enumeration))
        filled = fill(
            session.pattern or "?" * size,
            step.pattern,
            [(p.position, p.letter) for p in step.letters],
            "\n".join(session.said),
        )
        session.pattern = filled if filled.strip("?") else None
        clashes = session.clashes()
        if clashes and session.known:
            places = ", ".join(f"letter {i}" for i in clashes)
            return prompts.LETTERS_CLASH.format(places=places)
        self.look_up = not session.known
        return prompts.LETTERS_AGAINST_GUESS if clashes else prompts.LETTERS_IN

    def show_part(self, step: Want) -> str:
        session = self._session()
        if session.finished and step.part in ANSWERS:
            return ""  # "is it marbles? if not, reveal it", and it was
        part = next((o for o in session.options() if o == step.part), None)
        if part is None:
            raise InvalidInputError(f"this clue has no {step.part or 'such part'} to show.")
        if part == "start":
            self.opened = True  # as if it had just been typed: it is solved next
            return ""
        if part in ANSWERS and not self.chat.asked_to_show():
            # A misreading here can't be taken back, so a typed request is checked. Without
            # this `if`, it is granted at once, as a tap is.
            self.ask = True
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
            self.undone = self.undone or not fact  # they have been told nothing about it yet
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
        position = session.unexplained  # the same one again, if the model failed after it
        if position is None:
            position = session.cells().index("")
        letter = session.answer[position]
        session.unexplained = position
        session.given.add(position)
        notice(f"Letter {position + 1} is {letter}.")
        return prompts.ASKED["letter"].format(position=position + 1, letter=letter)
    session.shown.update(SHOWS.get(action, ()))
    return prompts.ASKED[action]


def _shown(session: Session, action: Action, reply: str) -> None:
    """The explanation went out: that option isn't offered again."""
    if action == "thoughts":
        session.thoughts_given = reply not in FALLBACKS
    elif action == "letter":
        session.unexplained = None
    elif session.finished and action in ("reveal", "best_guess", "recap"):
        session.recapped = True


def _remember(chat: Conversation, said: str, reply: str) -> None:
    if said:
        chat.history.append({"role": "user", "content": said[:MAX_HISTORY_CHARS]})
    chat.history.append({"role": "assistant", "content": reply[:MAX_HISTORY_CHARS]})
    del chat.history[:-HISTORY]


def _chat(chat: Conversation) -> Chat:
    now = chat.session.id if chat.session else None
    snapshot = ConversationSnapshot(history=chat.history, since=chat.since, open=now)
    return Chat(id=chat.id, snapshot=snapshot.model_dump(mode="json"))


def _practising(number: int, clue: PracticeClue) -> Session:
    """A built-in clue, ready to play."""
    return Session(
        clue.clue,
        clue.enumeration,
        practice=number,
        worksheet=clue.worksheet,
        known=True,
        started=True,
        made_by="builtin",
    )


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
    if guess == session.answer and not session.ruled_out:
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
    if session is None:
        return prompts.REPLY_NO_CLUE
    if session.finished or not session.answer or session.ruled_out:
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
            ruled_out=session.ruled_out,
        )
    if left := chat.unsolved()[-3:]:
        clues = "; ".join(f"{s.clue} ({s.enumeration})" for s in left)
        text += "\n\n" + prompts.LEFT.format(clues=clues)
    return text


def _plain(text: str) -> str:
    """The page shows plain text: drop markdown emphasis and invisible characters."""
    text = re.sub(r"[*`]", "", text)
    return "".join(c for c in text if unicodedata.category(c) != "Cf").strip()
