"""Saved sessions, practice choice, struggle counts and retention, on a real Postgres."""

import json
import os
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
import pytest

from cryptic_agent import cli
from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.llm.client import ScriptedLLM
from cryptic_agent.tutor.chat import NOTHING_LEFT
from cryptic_agent.tutor.practice import practice_clues
from cryptic_agent.tutor.store import (
    NOT_MIGRATED,
    UNREACHABLE,
    Parse,
    Record,
    Store,
    connect_store,
)
from tests.tutor.test_tutor import Page, call, say

URL_VAR = "CRYPTIC_AGENT_TEST_DATABASE_URL"  # a server to make cryptic_tutor_test on
NOWHERE = "postgresql://127.0.0.1:1/nowhere"
TEST_DB = "cryptic_tutor_test"


class Clock:
    def __init__(self) -> None:
        self.time = datetime(2026, 12, 24, 12, tzinfo=UTC)

    def __call__(self) -> datetime:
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
        response = self.http.get(f"/api/sessions/{self.state['id']}")
        assert response.status_code == 200, response.text
        self.state = response.json()["state"]
        return dict(response.json())

    def answer(self) -> str:
        return self.tutor.sessions[self.state["id"]].answer


@pytest.fixture
def page(lexicon_path: Path, store: Store) -> SavedPage:
    return SavedPage(lexicon_path, store)


def restarted(page: SavedPage, lexicon_path: Path, store: Store) -> SavedPage:
    """The same browser after the server was restarted."""
    again = SavedPage(lexicon_path, store)
    again.state = page.state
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
    assert query(Store(empty_url), "SELECT name FROM schema_migrations") == [("001_tutor.sql",)]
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
        page.tutor.own_clue(text, "7")

    assert query(store, "SELECT count(*) FROM clues")[0][0] == len(practice_clues()) + 1
    assert query(store, "SELECT count(*) FROM sessions")[0][0] == 2
    page.tutor.own_clue("Little glass balls from muddled rambles", "7")
    assert query(store, "SELECT count(*) FROM clues")[0][0] == len(practice_clues()) + 1


# --- saving and resuming ---


def test_everything_in_a_chat_is_saved(page: SavedPage, store: Store) -> None:
    page.practice().replies(say("Think of muddled.")).turn("indicator")
    page.replies(call("find_anagrams", letters="rambles", enumeration="7"), say("Perhaps.")).turn(
        "message", "is it an anagram?"
    )
    page.turn("guess", "ball").replies(say("Not quite.")).turn("guess", "baubles")
    page.replies(say("There.")).turn("reveal")

    kinds = [k for (k,) in query(store, "SELECT kind FROM session_events ORDER BY seq")]
    for kind in ("message", "tap", "guess", "tool", "reveal"):
        assert kind in kinds
    saved = query(store, "SELECT state, hints_used, wrong_guesses, mode FROM sessions")
    assert saved == [("revealed", ["indicator"], 2, "practice")]
    assert (120,) in query(store, "SELECT tokens FROM session_events")


def test_a_chat_resumes_after_a_restart_without_the_answer(
    page: SavedPage, lexicon_path: Path, store: Store
) -> None:
    page.practice().replies(say("Here.")).turn("letter")
    page.replies(call("verify_parse", **_sheet(0)), say("Maybe.")).turn("message", "hmm?")

    again = restarted(page, lexicon_path, store)
    resumed = again.resume()

    assert "MARBLES" not in json.dumps(resumed)  # nor in a tool call's saved arguments
    assert resumed["state"]["cells"] == ["M", "", "", "", "", "", ""]
    assert [m["from"] for m in resumed["messages"]] == [
        "tutor", "user", "notice", "tutor", "user", "tutor",
    ]  # fmt: skip
    assert resumed["messages"][-2]["text"] == "hmm?"
    again.replies(say("It's MARBLES."), say("Think of toys.")).turn("definition")
    assert again.last["text"] == "Think of toys."


def test_an_unknown_session_cannot_be_resumed(page: SavedPage) -> None:
    assert page.http.get(f"/api/sessions/{uuid.uuid4().hex}").status_code == 404


def test_an_own_clue_resumes_as_unsure_as_it_was(
    page: SavedPage, lexicon_path: Path, store: Store
) -> None:
    session = page.tutor.own_clue("Senator arranged wrongdoing", "7")
    page.state = session.state()

    again = restarted(page, lexicon_path, store)

    assert again.resume()["state"] == page.state
    assert query(store, "SELECT mode, parse_id, state FROM sessions") == [
        ("own clue", None, "playing")
    ]


# --- practice choice ---


def test_practice_order_and_the_two_week_rule(page: SavedPage, clock: Clock) -> None:
    first = page.practice().answer()
    page.replies(say("Yes.")).turn("guess", first)  # solved
    second = page.practice().answer()
    page.replies(say("So.")).turn("reveal")  # revealed
    others = [page.practice().answer() for _ in range(6)]  # opened and left
    assert [first, second, *others] == [c.worksheet.answer for c in practice_clues()]

    clock.forward(days=13)
    response = page.http.post("/api/practice", json={"seen": []})
    assert response.status_code == 422 and response.json()["detail"] == NOTHING_LEFT

    clock.forward(days=2)
    back = [page.practice().answer() for _ in range(7)]
    assert sorted(back) == sorted([second, *others])  # never the solved one
    assert page.http.post("/api/practice", json={"seen": []}).status_code == 422


def test_an_unplayed_clue_comes_before_an_old_one(page: SavedPage, clock: Clock) -> None:
    page.practice()
    clock.forward(days=30)

    assert page.practice().answer() == practice_clues()[1].worksheet.answer


def _sheet(number: int) -> dict[str, Any]:
    return dict(practice_clues()[number].worksheet.model_dump())


def played(
    store: Store, mechanism: str, *, state: str = "solved", hints: tuple[str, ...] = ()
) -> None:
    """A past session on some other clue of this technique."""
    sheet = _sheet(0)
    sheet["wordplay"][0]["mechanism"] = mechanism
    name = uuid.uuid4().hex
    store.start(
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
        )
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
    assert rows == [anagrams | {"shares": False}, hidden | {"shares": False}]

    played(store, "anagram")
    assert page.http.get("/api/progress").json()["techniques"][0] == anagrams | {
        "played": 5,
        "alone": 2,
        "shares": True,
    }


def test_the_same_clue_twice_counts_once(page: SavedPage, clock: Clock) -> None:
    page.practice().replies(say("So.")).turn("reveal")
    session = page.tutor.practice()  # opened on the next one, then left
    again = page.tutor.own_clue("Little glass balls from muddled rambles", "7")
    assert session.id != again.id

    rows = page.http.get("/api/progress").json()["techniques"]
    assert [(r["technique"], r["played"]) for r in rows] == [("anagram", 1), ("hidden_word", 1)]


# --- retention ---


def test_prune_drops_old_events_and_keeps_sessions_and_counts(
    page: SavedPage, lexicon_path: Path, store: Store, clock: Clock
) -> None:
    page.practice().replies(say("So.")).turn("reveal")
    counts = page.http.get("/api/progress").json()

    clock.forward(days=80)
    assert store.prune() == 0
    recent = page.practice()
    old, new = query(store, "SELECT id FROM sessions ORDER BY started_at")
    clock.forward(days=20)
    assert store.prune() > 0

    assert query(store, "SELECT DISTINCT session_id FROM session_events") == [new]
    assert query(store, "SELECT count(*) FROM sessions")[0][0] == 2
    assert query(store, f"SELECT snapshot FROM sessions WHERE id = '{old[0]}'") == [(None,)]
    after = page.http.get("/api/progress").json()
    assert after["techniques"][0] == counts["techniques"][0]
    again = restarted(recent, lexicon_path, store)
    again.state = {"id": old[0]}
    assert again.http.get(f"/api/sessions/{old[0]}").status_code == 404


# --- the database is down ---


def test_down_at_start_the_chat_runs_in_memory_with_a_warning(lexicon_path: Path) -> None:
    store, warning = connect_store(NOWHERE)
    assert store is None and warning == UNREACHABLE

    page = Page(ScriptedLLM([]), lexicon_path)
    page.tutor.warning = warning
    assert page.http.get("/api/info").json() == {"warning": UNREACHABLE}
    assert page.practice().state["practice"] == 0
    assert page.http.get("/api/progress").json() == {"saved": False, "techniques": []}
    assert page.http.get(f"/api/sessions/{page.state['id']}").status_code == 404


def test_an_unmigrated_database_is_named(empty_url: str) -> None:
    assert connect_store(empty_url) == (None, NOT_MIGRATED)


def test_down_during_a_chat_the_turn_still_works(
    page: SavedPage, lexicon_path: Path, store: Store, caplog: pytest.LogCaptureFixture
) -> None:
    page.practice()
    good, store.url = store.url, NOWHERE

    page.replies(say("Here.")).turn("indicator")
    assert page.last["text"] == "Here."
    assert "couldn't save" in caplog.text
    assert page.http.post("/api/practice", json={"seen": [0]}).status_code == 200
    assert page.http.get("/api/progress").status_code == 503
    assert restarted(page, lexicon_path, store).http.get(
        f"/api/sessions/{page.state['id']}"
    ).status_code == 503  # fmt: skip

    store.url = good
    page.replies(say("Back.")).turn("fodder")  # and saving picks up again
    assert query(store, "SELECT hints_used FROM sessions") == [(["indicator", "fodder"],)]
