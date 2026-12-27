"""Saved sessions, practice choice, struggle counts and retention, on a real Postgres."""

import json
import os
import socket
import threading
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
import pytest
from psycopg.types.json import Jsonb

from cryptic_agent import cli
from cryptic_agent.agent.verify import Verdict
from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.llm.client import ScriptedLLM
from cryptic_agent.tutor import store as store_module
from cryptic_agent.tutor.chat import (
    GREETING,
    NOTHING_LEFT,
    PRACTICE_AGAIN,
    PRACTICE_START,
    Conversation,
    Session,
    Snapshot,
    _chat,
    _record,
)
from cryptic_agent.tutor.practice import practice_clues
from cryptic_agent.tutor.store import (
    NOT_MIGRATED,
    NOT_SAVING,
    UNREACHABLE,
    Chat,
    Parse,
    Record,
    Store,
    StoreError,
    connect_store,
)
from cryptic_agent.tutor.typed import InvalidInputError
from tests.tutor.test_tutor import PROVEN, UNPROVEN, Page, both, call, say, want

URL_VAR = "CRYPTIC_AGENT_TEST_DATABASE_URL"  # a server to make cryptic_tutor_test on
NOWHERE = "postgresql://127.0.0.1:1/nowhere"
TEST_DB = "cryptic_tutor_test"


class Clock:
    def __init__(self) -> None:
        self.time = datetime(2026, 12, 24, 12, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.time += timedelta(microseconds=1)  # no two moments are the same
        return self.time

    def forward(self, **delta: float) -> None:
        self.time += timedelta(**delta)


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    server = os.environ.get(URL_VAR) or "postgresql:///postgres"
    try:
        admin = psycopg.connect(server, autocommit=True, connect_timeout=2)
    except psycopg.OperationalError as exc:
        if os.environ.get(URL_VAR):
            raise  # CI names a server: not reaching it is a failure, not a skip
        pytest.skip(f"Postgres isn't reachable ({str(exc).strip()}); set {URL_VAR}")
    with admin:
        admin.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
        admin.execute(f"CREATE DATABASE {TEST_DB}")
        yield psycopg.conninfo.make_conninfo(server, dbname=TEST_DB)
        admin.execute(f"DROP DATABASE {TEST_DB} WITH (FORCE)")


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def empty_url(database_url: str) -> str:
    with psycopg.connect(database_url) as conn:
        conn.execute("DROP SCHEMA public CASCADE")
        conn.execute("CREATE SCHEMA public")
    return database_url


@pytest.fixture
def store(empty_url: str, clock: Clock) -> Store:
    Store(empty_url).migrate()
    opened, warning = connect_store(empty_url, clock)
    assert opened and not warning
    return opened


def query(store: Store, sql: str) -> list[tuple[Any, ...]]:
    with psycopg.connect(store.url) as conn:
        return conn.execute(sql.encode()).fetchall()


class SavedPage(Page):
    def __init__(self, lexicon_path: Path, store: Store) -> None:
        super().__init__(ScriptedLLM([]), lexicon_path)
        self.tutor.store = store

    def resume(self) -> dict[str, Any]:
        response = self.http.get(self.url)
        assert response.status_code == 200, response.text
        self.see(response.json())
        return dict(response.json())

    def answer(self) -> str:
        return self.session.answer

    def open_own(self, clue: str, length: str = "7", **more: Any) -> Session:
        """The user's clue, open but not looked at yet."""
        session = self.tutor._open(self.chat, Session(clue, length, **more))
        self.look()
        return session

    def nothing_left(self) -> bool:
        with pytest.raises(InvalidInputError, match=NOTHING_LEFT[:40]):
            self.tutor.practice(self.chat)
        return True


@pytest.fixture
def page(lexicon_path: Path, store: Store) -> SavedPage:
    return SavedPage(lexicon_path, store)


def restarted(page: SavedPage, lexicon_path: Path, store: Store) -> SavedPage:
    """The same browser after the server was restarted."""
    again = SavedPage(lexicon_path, store)
    again.state = {**page.state}
    return again


# --- schema ---


def test_migrate_can_be_rerun(
    empty_url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CRYPTIC_AGENT_DATABASE_URL", empty_url)

    assert cli.main(["db", "migrate"]) == 0
    assert "001_tutor.sql" in capsys.readouterr().out
    assert cli.main(["db", "migrate"]) == 0
    assert "up to date" in capsys.readouterr().out
    names = [("001_tutor.sql",), ("002_conversations.sql",)]
    assert query(Store(empty_url), "SELECT name FROM schema_migrations ORDER BY name") == names
    assert cli.main(["db", "prune"]) == 0


def test_db_commands_report_an_unreachable_database(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CRYPTIC_AGENT_DATABASE_URL", NOWHERE)

    assert cli.main(["db", "migrate"]) == 2
    assert "error:" in capsys.readouterr().err


def test_fixed_vocabularies_are_enforced(store: Store, page: SavedPage) -> None:
    page.practice()

    for change in ("state = 'won'", "mode = 'exam'", "hints_used = '{guesswork}'"):
        with pytest.raises(psycopg.errors.CheckViolation):
            query(store, f"UPDATE sessions SET {change} RETURNING id")


def test_practice_clues_are_loaded_once_with_parses_and_facts(store: Store) -> None:
    counts = "SELECT (SELECT count(*) FROM clues), (SELECT count(*) FROM parses), "
    counts += "(SELECT count(*) FROM clue_facts), (SELECT count(*) FROM posts)"
    before = query(store, counts)
    connect_store(store.url)

    assert query(store, counts) == before
    assert before[0][:2] == (len(practice_clues()),) * 2 and before[0][3] == 0
    facts = query(store, "SELECT role, phrase, value FROM clue_facts")
    assert ("indicator", "muddled", "anagram") in facts
    assert ("definition", "Little glass balls", "MARBLES") in facts
    assert ("fodder", "rambles", "MARBLES") in facts


def test_replaying_a_clue_does_not_duplicate_it(page: SavedPage, store: Store) -> None:
    for text in ("Senator arranged wrongdoing", "senator  arranged, wrongdoing!"):
        page.open_own(text)

    assert query(store, "SELECT count(*) FROM clues")[0][0] == len(practice_clues()) + 1
    assert query(store, "SELECT count(*) FROM sessions")[0][0] == 2
    page.open_own("Little glass balls from muddled rambles")
    assert query(store, "SELECT count(*) FROM clues")[0][0] == len(practice_clues()) + 1


# --- saving and resuming ---


def test_everything_in_a_chat_is_saved(page: SavedPage, store: Store) -> None:
    page.practice().replies(say("Think of muddled.")).turn("indicator")
    page.replies(call("find_anagrams", letters="rambles", enumeration="7"), say("Perhaps.")).say(
        "is it an anagram?"
    )
    page.replies(say("Count.")).guess("ball").replies(say("Not quite.")).guess("baubles")
    page.replies(say("There.")).turn("reveal")

    kinds = [k for (k,) in query(store, "SELECT kind FROM session_events ORDER BY seq")]
    for kind in ("message", "tap", "tool", "reveal"):
        assert kind in kinds
    saved = query(store, "SELECT state, hints_used, wrong_guesses, mode FROM sessions")
    assert saved == [("revealed", ["indicator"], 2, "practice")]
    assert (120,) in query(store, "SELECT tokens FROM session_events")


def test_a_chat_resumes_after_a_restart_without_the_answer(
    page: SavedPage, lexicon_path: Path, store: Store
) -> None:
    page.practice().replies(say("Here.")).turn("letter")
    page.replies(call("verify_parse", **_sheet(0)), say("Maybe.")).say("hmm?")

    again = restarted(page, lexicon_path, store)
    resumed = again.resume()

    assert "MARBLES" not in json.dumps(resumed)  # nor in a tool call's saved arguments
    assert resumed["state"]["clue"]["cells"] == ["M", "", "", "", "", "", ""]
    assert [m["from"] for m in resumed["messages"]] == [
        "tutor", "user", "notice", "tutor", "user", "tutor",
    ]  # fmt: skip
    assert resumed["messages"][-2]["text"] == "hmm?"
    again.replies(say("It's MARBLES."), say("Think of toys.")).turn("definition")
    assert again.last["text"] == "Think of toys."


def test_an_unknown_session_cannot_be_resumed(page: SavedPage) -> None:
    assert page.http.get(f"/api/conversations/{uuid.uuid4().hex}").status_code == 404


def test_an_own_clue_resumes_as_unsure_as_it_was(
    page: SavedPage, lexicon_path: Path, store: Store
) -> None:
    page.open_own("Senator arranged wrongdoing")

    again = restarted(page, lexicon_path, store)

    assert again.resume()["state"]["clue"] == page.clue and again.options == ["start"]
    assert query(store, "SELECT mode, parse_id, state FROM sessions") == [
        ("own clue", None, "opened")
    ]


# --- practice choice ---


def test_practice_order_and_the_two_week_rule(page: SavedPage, clock: Clock) -> None:
    first = page.practice().answer()
    page.replies(say("Yes.")).guess(first)  # solved
    second = page.practice().answer()
    page.replies(say("So.")).turn("reveal")  # revealed
    others = []
    for _ in range(6):
        others.append(page.practice().answer())
        page.replies(say("Hm.")).turn("definition")  # played, then left
    assert [first, second, *others] == [c.worksheet.answer for c in practice_clues()]

    clock.forward(days=13)
    assert page.nothing_left()

    clock.forward(days=2)
    back = []
    for _ in range(7):
        back.append(page.practice().answer())
        page.replies(say("Hm.")).turn("definition")
    assert sorted(back) == sorted([second, *others])  # never the solved one
    assert page.nothing_left()


def test_an_unplayed_clue_comes_before_an_old_one(page: SavedPage, clock: Clock) -> None:
    page.practice().replies(say("Hm.")).turn("definition")
    clock.forward(days=30)

    assert page.practice().answer() == practice_clues()[1].worksheet.answer


def _sheet(number: int) -> dict[str, Any]:
    return dict(practice_clues()[number].worksheet.model_dump())


def played(
    store: Store,
    mechanism: str,
    *,
    state: str = "solved",
    hints: tuple[str, ...] = (),
    indicator: str | None = "muddled",
) -> None:
    """A past session on some other clue of this technique."""
    sheet = _sheet(0)
    sheet["wordplay"][0] |= {"mechanism": mechanism, "indicator": indicator}
    name = uuid.uuid4().hex
    store.start(
        Chat(id=name, snapshot={}),
        Record(
            id=name,
            clue=f"made up {name}",
            enumeration="7",
            answer="MARBLES",
            mode="own clue",
            state=state,
            hints_used=list(hints),
            wrong_guesses=0,
            parse=Parse(
                worksheet=Worksheet.model_validate(sheet), made_by="solver", status="known"
            ),
            snapshot={},
        ),
    )


def test_practice_leans_towards_the_weakest_technique(page: SavedPage, store: Store) -> None:
    for _ in range(5):
        played(store, "anagram")  # no trouble
        played(store, "reversal", hints=("indicator",))  # always needs help
    for _ in range(4):
        played(store, "acrostic", state="revealed")  # too few to count yet

    assert page.practice().answer() == "PEEK"  # the reversal
    assert page.practice().answer() == "MARBLES"  # then in the usual order


def test_struggles_are_counted_per_clue_and_shares_need_five(page: SavedPage, store: Store) -> None:
    assert page.http.get("/api/progress").json() == {"saved": True, "techniques": []}
    played(store, "anagram")
    played(store, "anagram", hints=("definition",))
    played(store, "anagram", hints=("indicator",))
    played(store, "anagram", state="revealed")
    played(store, "hidden_word", state="left")

    rows = page.http.get("/api/progress").json()["techniques"]
    anagrams = {"technique": "anagram", "played": 4, "alone": 1, "needed": 2, "revealed": 1}
    hidden = {"technique": "hidden_word", "played": 1, "alone": 0, "needed": 0, "revealed": 0}
    anagrams["indicated"] = hidden["indicated"] = True
    assert rows == [anagrams | {"shares": False}, hidden | {"shares": False}]

    played(store, "anagram")
    assert page.http.get("/api/progress").json()["techniques"][0] == anagrams | {
        "played": 5,
        "alone": 2,
        "shares": True,
    }


def progress(page: SavedPage) -> dict[str, dict[str, Any]]:
    return {r["technique"]: r for r in page.http.get("/api/progress").json()["techniques"]}


def test_the_same_clue_twice_counts_once(page: SavedPage, store: Store) -> None:
    page.practice().replies(say("So.")).turn("reveal")
    clue = practice_clues()[0]
    page.open_own(clue.clue, worksheet=clue.worksheet, known=True, started=True)
    page.replies(say("Yes.")).guess("marbles")

    assert query(store, "SELECT state FROM sessions ORDER BY started_at") == [
        ("revealed",),
        ("solved",),
    ]
    assert progress(page)["anagram"] | {"technique": ""} == {
        "technique": "",
        "played": 1,
        "alone": 1,
        "needed": 1,
        "revealed": 1,
        "indicated": True,
        "shares": False,
    }


def test_opening_a_clue_is_not_playing_it(page: SavedPage, store: Store, clock: Clock) -> None:
    first = page.practice().answer()
    second = page.practice().answer()  # pressing Practice again offers another
    assert first != second and progress(page) == {}

    page.replies(say("So.")).turn("indicator")  # playing: its technique stays unnamed
    assert progress(page) == {}
    page.practice()
    assert list(progress(page)) == ["hidden_word"]
    assert query(store, "SELECT state FROM sessions ORDER BY started_at") == [
        ("opened",),
        ("left",),
        ("opened",),
    ]

    clock.forward(days=15)
    offered = [page.practice().answer() for _ in range(8)]
    assert second not in offered  # played: after every unplayed one
    assert len(set(offered[:7])) == 7
    assert offered[7] == offered[0]  # the longest unopened comes round again


def test_a_step_without_an_indicator_never_needs_one(page: SavedPage, store: Store) -> None:
    for _ in range(5):
        played(store, "charade", state="revealed", indicator=None)
        played(store, "reversal", hints=("indicator",))
    row = progress(page)["charade"]

    assert (row["needed"], row["revealed"], row["indicated"]) == (0, 5, False)
    # Revealed counts towards the weakest: the charade (BUTTERCUP) beats the reversal.
    played(store, "reversal")
    assert page.practice().answer() == "BUTTERCUP"


def test_an_unproven_parse_is_neither_answered_counted_nor_practised(
    page: SavedPage, store: Store
) -> None:
    sheet = Worksheet.model_validate(UNPROVEN)  # pencilled
    first = page.open_own("Senator arranged crime", worksheet=sheet, started=True)
    page.replies(say("Perhaps.")).say("no idea")
    page.open_own("Something else", "4")  # leaves it
    assert query(store, f"SELECT state FROM sessions WHERE id = '{first.id}'") == [("left",)]

    own = "FROM clues WHERE text = 'Senator arranged crime'"
    assert query(store, f"SELECT answer {own}") == [(None,)]
    assert progress(page) == {}
    query(store, "UPDATE sessions SET state = 'solved' WHERE mode = 'practice' RETURNING 1")

    # Proven in the chat later: the session moves to the new parse, which is the tutor's.
    query(store, f"DELETE FROM sessions WHERE id <> '{first.id}' RETURNING 1")
    page.chat.session = first
    page.look()
    page.replies(call("verify_parse", **PROVEN), say("Good.")).say("anagram?")
    assert query(store, f"SELECT answer {own}") == [("TREASON",)]
    assert query(
        store,
        "SELECT p.made_by, p.status, s.state FROM sessions s JOIN parses p ON p.id = s.parse_id",
    ) == [("tutor", "known", "playing")]
    page.open_own("Another one", "4")
    assert list(progress(page)) == ["anagram"]


def test_practice_uses_only_built_in_and_blog_parses(store: Store) -> None:
    played(store, "anagram", state="left")  # a known parse, but the solver's
    query(store, "UPDATE sessions SET state = 'opened' RETURNING 1")
    offered = []
    for _ in practice_clues():
        pick = store.next_practice()
        assert pick
        offered.append(pick.clue)
        query(
            store,
            "INSERT INTO sessions (id, conversation_id, clue_id, mode, state, started_at, "
            f"last_used_at) SELECT '{uuid.uuid4().hex}', min(id), {pick.clue_id}, 'practice', "
            "'solved', now(), now() FROM conversations RETURNING 1",
        )

    assert sorted(offered) == sorted(c.clue for c in practice_clues())
    assert store.next_practice() is None


def test_what_counts_and_what_does_not(page: SavedPage, store: Store) -> None:
    while page.practice().answer() != "FRIEND":
        page.replies(say("x")).turn("definition")
    query(store, "DELETE FROM sessions WHERE state = 'left' RETURNING 1")
    page.replies(say("So.")).turn("reveal")
    page.replies(say("It's there.")).turn("indicator")  # after the answer: no longer a hint

    assert query(store, "SELECT hints_used FROM sessions WHERE state = 'revealed'") == [([],)]
    assert list(progress(page)) == ["container"]  # the "other" step is no technique


def test_a_repeated_wrong_guess_in_one_turn_counts_once(page: SavedPage, store: Store) -> None:
    page.practice().replies(
        want("submit_guess", word="baubles"), want("submit_guess", word="baubles"), say("No.")
    ).say("is it baubles?")
    assert query(store, "SELECT wrong_guesses FROM sessions") == [(1,)]

    page.replies(say("No.")).guess("baubles")  # another turn, another guess
    assert query(store, "SELECT wrong_guesses FROM sessions") == [(2,)]


def test_nul_characters_do_not_stop_saving(page: SavedPage, store: Store) -> None:
    page.practice().replies(
        call("find_anagrams", letters="ram\0bles", enumeration="7"), say("Per\0haps.")
    ).say("a\0b")
    assert "\\u0000b" not in page.prompt(0)  # nor does the user's reach the model
    page.replies(say("Here.")).turn("indicator")

    assert store.failed is False
    assert query(store, "SELECT hints_used FROM sessions") == [(["indicator"],)]
    assert ("tool",) in query(store, "SELECT kind FROM session_events")


# --- retention ---


def test_prune_drops_old_events_and_keeps_sessions_and_counts(
    page: SavedPage, lexicon_path: Path, store: Store, clock: Clock
) -> None:
    page.practice().replies(say("So.")).turn("reveal")
    counts = page.http.get("/api/progress").json()

    clock.forward(days=80)
    assert store.prune() == 0
    page.practice()
    old, new = query(store, "SELECT id FROM sessions ORDER BY started_at")
    page.replies(say("Hm.")).say("still here")  # the second clue, in the same conversation
    clock.forward(days=20)
    assert store.prune() > 0

    assert query(store, "SELECT DISTINCT session_id FROM session_events") == [new]
    assert query(store, "SELECT count(*) FROM sessions")[0][0] == 2
    assert query(store, f"SELECT snapshot FROM sessions WHERE id = '{old[0]}'") == [(None,)]
    after = page.http.get("/api/progress").json()
    assert after["techniques"][0] == counts["techniques"][0]
    again = restarted(page, lexicon_path, store)
    assert [m["text"] for m in again.resume()["messages"]] == ["still here", "Hm."]
    assert again.session.id == new[0] and again.chat.past == []

    clock.forward(days=100)
    assert store.prune() > 0
    assert restarted(page, lexicon_path, store).http.get(page.url).status_code == 404


def last_used(store: Store) -> datetime:
    value = query(store, "SELECT max(last_used_at) FROM sessions")[0][0]
    assert isinstance(value, datetime)
    return value


def test_a_clue_comes_back_after_exactly_two_weeks(
    page: SavedPage, store: Store, clock: Clock
) -> None:
    page.practice()
    clock.forward(days=3)
    page.replies(say("So.")).turn("reveal")  # the two weeks run from the last use
    used = last_used(store)
    query(
        store,
        "INSERT INTO sessions (id, conversation_id, clue_id, mode, state, started_at, "
        "last_used_at) SELECT md5(c.id::text), (SELECT id FROM conversations), c.id, "
        "'practice', 'solved', now(), now() FROM clues c "
        "WHERE c.id NOT IN (SELECT clue_id FROM sessions) RETURNING 1",
    )

    clock.time = used + timedelta(days=14) - timedelta(seconds=1)
    assert store.next_practice() is None
    clock.time = used + timedelta(days=14)
    pick = store.next_practice()
    assert pick and pick.clue == practice_clues()[0].clue


def test_chats_are_kept_for_exactly_three_months_and_pruned_at_start(
    page: SavedPage, store: Store, clock: Clock
) -> None:
    page.turn("practice")
    used = last_used(store)  # 24 December
    due = used.replace(year=2027, month=3)

    clock.time = due - timedelta(seconds=1)
    assert connect_store(store.url, clock)[0]
    assert query(store, "SELECT count(*) FROM session_events") == [(3,)]
    clock.time = due + timedelta(seconds=1)
    assert connect_store(store.url, clock)[0]
    assert query(store, "SELECT count(*) FROM session_events") == [(0,)]


def test_a_chat_saved_while_pruning_keeps_all_of_itself(
    page: SavedPage, store: Store, clock: Clock
) -> None:
    page.practice()
    clock.forward(days=100)
    deleted: list[int] = []
    worker = threading.Thread(target=lambda: deleted.append(store.prune()))
    with psycopg.connect(store.url) as saving:  # a turn, about to commit
        saving.execute("UPDATE conversations SET last_used_at = %s", [clock()])
        saving.execute("UPDATE sessions SET last_used_at = %s", [clock()])
        worker.start()
        worker.join(0.5)
    worker.join()

    assert deleted == [0]
    assert query(store, "SELECT snapshot IS NOT NULL FROM sessions") == [(True,)]


def test_a_pruned_chat_leaves_the_servers_memory_too(
    page: SavedPage, store: Store, clock: Clock
) -> None:
    page.practice().replies(say("Here.")).say("old words")
    chat = page.chat
    clock.forward(days=100)
    assert store.prune() > 0

    with chat.lock:  # a turn is running: leave it be
        assert page.tutor.find(chat.id) is chat
    response = page.http.post(f"{page.url}/turn", json={"action": "indicator"})
    assert response.status_code == 404 and chat.id not in page.tutor.conversations
    assert query(store, "SELECT snapshot, (SELECT count(*) FROM session_events) FROM sessions") == [
        (None, 0)
    ]


# --- the database is down ---


def test_down_at_start_the_chat_runs_in_memory_with_a_warning(lexicon_path: Path) -> None:
    store, warning = connect_store(NOWHERE)
    assert store is None and warning == UNREACHABLE

    page = Page(ScriptedLLM([]), lexicon_path)
    page.tutor.warning = warning
    assert page.http.get("/api/info").json() == {"warning": UNREACHABLE}
    assert page.practice().state["practice"] == 0
    assert page.http.get("/api/progress").json() == {"saved": False, "techniques": []}
    # not 404: the browser must keep the id for when the database is back
    assert page.http.get(page.url).status_code == 503


def test_without_a_database_a_solved_clue_is_not_offered_again(lexicon_path: Path) -> None:
    page = Page(ScriptedLLM([say("Yes.")] * 8), lexicon_path)
    page.practice().guess("marbles")

    offered = [page.practice().state["practice"] for _ in range(8)]
    assert offered == [*range(1, 8), 1]  # not 0, though all have been seen
    another = page.tutor.open()[0]
    assert page.tutor.practice(another).practice == 1  # nor in another conversation


def test_an_unmigrated_database_is_named(empty_url: str) -> None:
    assert connect_store(empty_url) == (None, NOT_MIGRATED)


def test_down_during_a_chat_the_turn_still_works(
    page: SavedPage,
    lexicon_path: Path,
    store: Store,
    clock: Clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def warned(action: str) -> str:
        page.replies(say("Here."))
        response = page.http.post(f"{page.url}/turn", json=page.look().sends(action)).json()
        assert response["messages"][-1]["text"] == "Here."
        return str(response["warning"])

    assert page.turn("practice").state["saved"] is True
    good, store.url = store.url, NOWHERE

    assert warned("indicator") == NOT_SAVING
    assert "couldn't save" in caplog.text
    assert page.http.get("/api/info").json() == {"warning": NOT_SAVING}
    assert page.http.get("/api/progress").status_code == 503
    again = restarted(page, lexicon_path, store)
    assert again.http.get(page.url).status_code == 503
    # The database is back, but it is left alone for a short while after a failure.
    store.url = good
    assert warned("fodder") == NOT_SAVING
    assert query(store, "SELECT hints_used FROM sessions") == [([],)]
    clock.forward(seconds=31)
    assert warned("technique") == ""
    assert query(store, "SELECT hints_used FROM sessions") == [
        (["indicator", "fodder", "technique"],)
    ]
    store.url = NOWHERE
    assert page.practice().state["practice"] == 1  # a built-in one


def test_a_locked_database_does_not_hang_the_turn(page: SavedPage, store: Store) -> None:
    page.practice()
    with psycopg.connect(store.url) as blocker:
        blocker.execute("LOCK TABLE sessions IN ACCESS EXCLUSIVE MODE")
        began = time.monotonic()
        worker = threading.Thread(
            target=lambda: page.replies(say("Here.")).turn("indicator"), daemon=True
        )
        worker.start()
        worker.join(8)
        hung = worker.is_alive()
    worker.join()

    assert not hung and time.monotonic() - began < 8 and page.last["text"] == "Here."


def test_a_server_that_never_answers_is_given_up_on() -> None:
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        url = f"postgresql://127.0.0.1:{silent.getsockname()[1]}/nowhere"
        failed: list[Exception] = []

        def connect() -> None:
            try:
                Store(url).pending()
            except StoreError as exc:
                failed.append(exc)

        worker = threading.Thread(target=connect, daemon=True)
        worker.start()
        worker.join(8)
        assert failed


# --- restoring ---


def test_every_saved_field_survives_a_restart(
    page: SavedPage, lexicon_path: Path, store: Store
) -> None:
    sheet = Worksheet.model_validate(PROVEN)
    changed: dict[str, Any] = {  # none of these is a Session's default
        "clue": "Senator arranged crime",
        "enumeration": "7",
        "pattern": "T??????",
        "practice": -3,
        "worksheet": sheet,
        "verdict": Verdict(answer="TREASON", status="pencilled", checks=[], remainders=("REASON",)),
        "known": True,
        "started": True,
        "thoughts_given": True,
        "finished": True,
        "recapped": True,
        "given": {0, 2},
        "shown": {"indicator"},
        "said": ["a theory"],
        "replies": ["a reply"],
        "offered": {"TEASONS"},
        "tried": {"ATONERS"},
        "solver_answer": "TREASON",
        "made_by": "tutor",
        "touched": True,
        "revealed": True,
        "hints": ["letter"],
        "wrong_guesses": 3,
    }
    assert set(changed) == set(Snapshot.model_fields), "give the new field a value here"
    plain = Session("x", "1")
    session = Session(**changed)
    assert not [n for n in changed if n not in ("clue", "enumeration")
                and getattr(plain, n) == changed[n]]  # fmt: skip
    chat = Conversation(session=session)
    store.save(_chat(chat), _record(session))

    found = restarted(page, lexicon_path, store).tutor.find(chat.id)
    again = found and found.session

    assert again and {n: getattr(again, n) for n in changed} == changed


def test_a_snapshot_from_another_version_starts_afresh(
    page: SavedPage, lexicon_path: Path, store: Store, caplog: pytest.LogCaptureFixture
) -> None:
    page.turn("practice").practice()
    second = f"UPDATE sessions SET snapshot = snapshot - 'hints' WHERE id = '{page.session.id}'"
    query(store, second + " RETURNING 1")

    again = restarted(page, lexicon_path, store)

    assert again.resume()["state"]["clue"] is None  # not the clue before it
    assert "can't restore session" in caplog.text and len(again.chat.past) == 1
    query(store, "UPDATE conversations SET snapshot = '{}' RETURNING 1")
    assert restarted(page, lexicon_path, store).http.get(page.url).status_code == 404


def test_resuming_waits_for_a_running_turn_and_loads_once(
    page: SavedPage, lexicon_path: Path, store: Store
) -> None:
    page.practice()
    again = restarted(page, lexicon_path, store)
    chat = again.tutor.find(page.state["id"])
    assert chat
    assert again.tutor._add(Conversation(id=chat.id)) is chat

    done: list[int] = []
    url = page.url
    with chat.lock:
        worker = threading.Thread(target=lambda: done.append(again.http.get(url).status_code))
        worker.start()
        worker.join(0.5)
        assert not done
    worker.join()
    assert done == [200]


def test_a_better_answer_after_the_best_guess_is_not_a_reveal(
    page: SavedPage, store: Store
) -> None:
    wrong = Worksheet.model_validate(PROVEN | {"answer": "ATONERS"})
    page.open_own("Senator arranged crime", worksheet=wrong, started=True)
    page.replies(say("My guess.")).turn("best_guess")
    page.replies(call("verify_parse", **PROVEN), say("Better.")).say("hmm?")

    assert query(store, "SELECT state FROM sessions") == [("playing",)]
    page.replies(say("Yes.")).guess("treason")  # they never saw this one
    assert query(store, "SELECT state FROM sessions") == [("solved",)]


def test_a_blog_clue_never_looks_like_a_built_in_position(page: SavedPage, store: Store) -> None:
    store.start(
        Chat(id="another", snapshot={}),
        Record(
            id=uuid.uuid4().hex,
            clue="a clue from a blog",
            enumeration="7",
            answer="MARBLES",
            mode="own clue",
            state="opened",
            hints_used=[],
            wrong_guesses=0,
            parse=Parse(worksheet=practice_clues()[0].worksheet, made_by="blogger", status="known"),
            snapshot={},
        ),
    )
    offered = [page.practice().state["practice"] for _ in range(9)]

    assert offered[:8] == list(range(8))  # built-ins by their place in the list
    assert offered[8] < 0


# --- schema changes ---


def test_a_migration_is_all_or_nothing_and_may_be_slow(
    empty_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = store_module._migrations()
    broken = {"999_broken.sql": b"CREATE TABLE half (id int); SELECT 1 / 0;"}
    monkeypatch.setattr(store_module, "_migrations", lambda: good | broken)
    with pytest.raises(StoreError):
        Store(empty_url).migrate()
    assert query(Store(empty_url), "SELECT to_regclass('half')::text") == [(None,)]

    slow = {"999_slow.sql": b"SELECT pg_sleep(2.5)"}  # longer than a chat may wait
    monkeypatch.setattr(store_module, "_migrations", lambda: good | slow)
    assert Store(empty_url).migrate() == ["999_slow.sql"]


def test_two_migrations_take_turns(empty_url: str) -> None:
    applied: list[list[str]] = []
    worker = threading.Thread(target=lambda: applied.append(Store(empty_url).migrate()))
    with psycopg.connect(empty_url, autocommit=True) as other:
        other.execute("SELECT pg_advisory_lock(hashtext('cryptic-tutor-migrate'))")
        worker.start()
        worker.join(0.5)
        assert not applied
    worker.join()
    assert applied == [["001_tutor.sql", "002_conversations.sql"]]


# --- one conversation, many clues ---


def test_a_reload_restores_the_whole_chat_across_clues(
    page: SavedPage, lexicon_path: Path, store: Store
) -> None:
    page.turn("practice").replies(want("show_part", part="indicator"), say("It's 'muddled'."))
    page.say("which word is the signal?").replies(want("practice_clue"))
    page.say("another one!").replies(say("Look at the end.")).turn("definition")

    again = restarted(page, lexicon_path, store)
    resumed = again.resume()

    assert [m["text"] for m in resumed["messages"]] == [
        GREETING, "Give me a practice clue", PRACTICE_START, "which word is the signal?",
        "It's 'muddled'.", "another one!", PRACTICE_AGAIN, "Definition", "Look at the end.",
    ]  # fmt: skip
    assert resumed["state"] == page.http.get(page.url).json()["state"]
    assert again.state["words"][0] == "Stale" and again.state["highlights"] == {
        "definition": [3, 4]
    }
    assert "MARBLES" not in json.dumps(resumed) and "LEMON" not in json.dumps(resumed)
    assert query(store, "SELECT state, hints_used FROM sessions ORDER BY started_at") == [
        ("left", ["indicator"]),
        ("playing", ["definition"]),
    ]
    # The clue they left is still kept secret.
    again.replies(say("It was MARBLES."), say("You left that one.")).say("what was the first?")
    assert again.last["text"] == "You left that one."


def test_moving_on_does_not_restart_the_two_weeks(
    page: SavedPage, store: Store, clock: Clock
) -> None:
    page.practice().replies(say("So.")).turn("reveal")
    clock.forward(days=13)
    page.replies(want("practice_clue")).say("another one")  # now it is left alone
    clock.forward(days=2)
    query(store, "DELETE FROM parses WHERE clue_id > 2 RETURNING 1")

    assert page.practice().answer() == "MARBLES"


def test_only_a_chat_that_was_used_is_saved(page: SavedPage, store: Store) -> None:
    assert query(store, "SELECT count(*) FROM conversations") == [(0,)]
    page.replies(say("Letters mixed up.")).say("what's an anagram?")

    assert query(store, "SELECT count(*), count(session_id) FROM session_events") == [(3, 0)]
    assert len(page.resume()["messages"]) == 3 and page.clue is None


def test_what_was_said_without_a_clue_goes_after_three_months_too(
    page: SavedPage, store: Store, clock: Clock
) -> None:
    page.replies(say("Letters mixed up.")).say("what's an anagram?")
    clock.forward(days=60)
    page.replies(say("Backwards.")).say("what's a reversal?")
    clock.forward(days=40)

    assert "what's an anagram?" in str(query(store, "SELECT snapshot FROM conversations"))
    assert store.prune() == 3
    assert "what's an anagram?" not in str(query(store, "SELECT snapshot FROM conversations"))
    assert [m["text"] for m in page.resume()["messages"]] == ["what's a reversal?", "Backwards."]


def test_a_running_server_forgets_old_words_too(
    page: SavedPage, store: Store, clock: Clock
) -> None:
    for text in ("first", "second", "third"):  # never 3 months between two of them
        page.replies(say("Hm.")).say(text)
        clock.forward(days=50)

    saved = str(query(store, "SELECT snapshot FROM conversations"))
    assert "third" in saved and "first" not in saved
    assert "first" not in str(page.chat.loose)


def test_what_was_typed_before_the_first_clue_is_not_kept_with_it(
    page: SavedPage, lexicon_path: Path, store: Store
) -> None:
    clue = "Crime of broken Senator"
    page.replies(want("own_clue", clue=clue), say("How long?")).say(clue)
    again = restarted(page, lexicon_path, store)
    again.resume()
    again.replies(want("own_clue", clue=clue, length="7")).say("7")  # it is still understood
    assert again.state["words"] == clue.split() and again.chat.loose == []


def test_a_reopened_clue_is_the_open_one_after_a_restart(
    page: SavedPage, lexicon_path: Path, store: Store
) -> None:
    first = page.turn("practice").session
    page.replies(want("practice_clue")).say("another")
    page.replies(want("own_clue", clue=first.clue)).say(f"back to {first.clue}")
    assert page.session.id == first.id

    again = restarted(page, lexicon_path, store)
    assert again.resume()["state"]["clue"]["session"] == first.id
    assert [s.answer for s in again.chat.past] == ["LEMON"]


def test_asking_for_another_clue_is_not_playing_this_one(page: SavedPage, store: Store) -> None:
    page.turn("practice").replies(want("practice_clue")).say("not this one")
    page.replies(want("progress"), say("Too early.")).say("how am I doing?")
    assert query(store, "SELECT state FROM sessions") == [("opened",), ("opened",)]


def test_a_clue_solved_and_left_in_one_message_is_saved_as_solved(
    page: SavedPage, store: Store
) -> None:
    page.practice().replies(both(want("submit_guess", word="marbles"), want("practice_clue")))
    page.say("it's marbles, another!")

    assert page.answer() == "LEMON" and page.messages[0]["text"] == "Yes, MARBLES is right."
    assert query(store, "SELECT state FROM sessions ORDER BY started_at") == [
        ("solved",),
        ("opened",),
    ]


def test_a_kind_of_clue_is_picked_from_the_database(page: SavedPage, store: Store) -> None:
    ask = want("practice_clue", technique="reversal")
    page.replies(ask).say("a reversal please")
    assert page.answer() == "PEEK"
    page.replies(ask, say("That's the only one.")).say("another reversal")  # only opened, but open
    assert page.answer() == "PEEK" and "no practice clue of this kind" in page.prompt()


def test_the_tutor_reads_the_same_counts(page: SavedPage, store: Store) -> None:
    played(store, "anagram", hints=("indicator",))
    page.replies(want("progress"), say("Early days.")).say("how am I doing?")
    line = "played 1, solved without help 0, needed the indicator 1, revealed 0"
    assert line in page.prompt()

    store.url = NOWHERE
    page.replies(want("progress"), say("I can't tell.")).say("and now?")
    assert "can't be reached" in page.prompt()


def test_a_clue_in_the_database_is_not_an_invented_one(page: SavedPage, store: Store) -> None:
    page.open_own("Quiet fruit upset the waiter", "5")
    chat, _ = page.tutor.open()
    for text, problem in (
        ("Remember Quiet fruit upset the waiter (5)", False),
        ("Remember Quiet fruit upset the cook (5)", True),
    ):
        assert bool(page.tutor._problem(chat, text)) == problem


OLD_SNAPSHOT = {  # as 001's tutor saved it
    "clue": "Little glass balls from muddled rambles", "enumeration": "7", "pattern": None,
    "practice": 0, "worksheet": _sheet(0), "verdict": None, "known": True, "started": True,
    "thoughts_given": False, "finished": False, "recapped": False, "given": [0],
    "shown": ["indicator"], "said": ["hello"], "replies": ["Hi."], "offered": [], "tried": [],
    "solver_answer": "", "history": [{"role": "user", "content": "hello"}],
    "made_by": "builtin", "touched": True, "revealed": False, "hints": ["indicator", "letter"],
    "wrong_guesses": 1,
}  # fmt: skip


def test_upgrading_a_database_with_saved_sessions(
    empty_url: str, lexicon_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    everything = store_module._migrations()
    first = {"001_tutor.sql": everything["001_tutor.sql"]}
    with monkeypatch.context() as patch:
        patch.setattr(store_module, "_migrations", lambda: first)
        Store(empty_url).migrate()
    with psycopg.connect(empty_url) as conn:
        conn.execute("INSERT INTO clues (text, text_key, enumeration) VALUES ('c', 'c', '7')")
        for name, snapshot, age in (("old", Jsonb(OLD_SNAPSHOT), 1), ("pruned", None, 200)):
            conn.execute(
                "INSERT INTO sessions (id, clue_id, mode, state, hints_used, wrong_guesses, "
                "started_at, last_used_at, snapshot) SELECT %s, id, 'practice', 'playing', "
                "'{indicator,letter}', 1, %s, %s, %s FROM clues",
                [name, *[clock() - timedelta(days=age)] * 2, snapshot],
            )
        said = [{"from": "user", "text": "hello"}, {"from": "tutor", "text": "Hi."}]
        for seq, payload in enumerate(said, 1):
            conn.execute(
                "INSERT INTO session_events (session_id, seq, kind, payload) "
                "VALUES ('old', %s, 'message', %s)",
                [seq, Jsonb(payload)],
            )
    assert connect_store(empty_url, clock) == (None, NOT_MIGRATED)

    assert Store(empty_url).migrate() == ["002_conversations.sql"]
    store, warning = connect_store(empty_url, clock)
    assert store and not warning
    page = SavedPage(lexicon_path, store)
    page.state["id"] = "old"  # what the browser remembers from before

    assert [m["text"] for m in page.resume()["messages"]] == ["hello", "Hi."]
    assert page.state["cells"][0] == "M" and page.state["highlights"] == {"indicator": [4]}
    assert page.http.get("/api/conversations/pruned").status_code == 404
    page.replies(want("practice_clue")).say("another one")
    assert len(page.resume()["messages"]) == 4 and page.answer() == "LEMON"
    assert query(
        store, "SELECT id, state, hints_used, wrong_guesses FROM sessions WHERE id = 'old'"
    ) == [("old", "left", ["indicator", "letter"], 1)]
