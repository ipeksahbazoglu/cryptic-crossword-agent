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

from cryptic_agent import cli
from cryptic_agent.agent.verify import Verdict
from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.llm.client import ScriptedLLM
from cryptic_agent.tutor import store as store_module
from cryptic_agent.tutor.chat import NOTHING_LEFT, Session, Snapshot, _record
from cryptic_agent.tutor.practice import practice_clues
from cryptic_agent.tutor.store import (
    NOT_MIGRATED,
    NOT_SAVING,
    UNREACHABLE,
    Parse,
    Record,
    Store,
    StoreError,
    connect_store,
)
from tests.tutor.test_tutor import PROVEN, UNPROVEN, Page, call, say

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
        ("own clue", None, "opened")
    ]


# --- practice choice ---


def test_practice_order_and_the_two_week_rule(page: SavedPage, clock: Clock) -> None:
    first = page.practice().answer()
    page.replies(say("Yes.")).turn("guess", first)  # solved
    second = page.practice().answer()
    page.replies(say("So.")).turn("reveal")  # revealed
    others = []
    for _ in range(6):
        others.append(page.practice().answer())
        page.replies(say("Hm.")).turn("definition")  # played, then left
    assert [first, second, *others] == [c.worksheet.answer for c in practice_clues()]

    clock.forward(days=13)
    response = page.http.post("/api/practice", json={"seen": []})
    assert response.status_code == 422 and response.json()["detail"] == NOTHING_LEFT

    clock.forward(days=2)
    back = []
    for _ in range(7):
        back.append(page.practice().answer())
        page.replies(say("Hm.")).turn("definition")
    assert sorted(back) == sorted([second, *others])  # never the solved one
    assert page.http.post("/api/practice", json={"seen": []}).status_code == 422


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
    again = page.tutor.own_clue("Little glass balls from muddled rambles", "7")
    again.worksheet, again.known = practice_clues()[0].worksheet, True
    page.state = again.state() | {"id": again.id}
    again.started = True
    page.replies(say("Yes.")).turn("guess", "marbles")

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
    session = page.tutor.own_clue("Senator arranged crime", "7")
    session.worksheet, session.started = sheet, True
    page.state = session.state()
    page.replies(say("Perhaps.")).turn("message", "no idea")
    page.tutor.own_clue("Something else", "4")  # leaves it

    own = "FROM clues WHERE text = 'Senator arranged crime'"
    assert query(store, f"SELECT answer {own}") == [(None,)]
    assert progress(page) == {}
    query(store, "UPDATE sessions SET state = 'solved' WHERE mode = 'practice' RETURNING 1")

    # Proven in the chat later: the session moves to the new parse, which is the tutor's.
    page.replies(call("verify_parse", **PROVEN), say("Good.")).turn("message", "anagram?")
    assert query(store, f"SELECT answer {own}") == [("TREASON",)]
    assert query(
        store,
        "SELECT p.made_by, p.status, s.state FROM sessions s JOIN parses p ON p.id = s.parse_id",
    ) == [("tutor", "known", "playing")]
    page.tutor.own_clue("Another one", "4")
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
            "INSERT INTO sessions (id, clue_id, mode, state, started_at, last_used_at) "
            f"VALUES ('{uuid.uuid4().hex}', {pick.clue_id}, 'practice', 'solved', now(), now()) "
            "RETURNING 1",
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
        call("submit_guess", word="baubles"), call("submit_guess", word="baubles"), say("No.")
    ).turn("message", "is it baubles?")
    assert query(store, "SELECT wrong_guesses FROM sessions") == [(1,)]

    page.replies(say("No.")).turn("guess", "baubles")  # another turn, another guess
    assert query(store, "SELECT wrong_guesses FROM sessions") == [(2,)]


def test_nul_characters_do_not_stop_saving(page: SavedPage, store: Store) -> None:
    page.practice().replies(
        call("find_anagrams", letters="ram\0bles", enumeration="7"), say("Per\0haps.")
    ).turn("message", "a\0b")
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
        "INSERT INTO sessions (id, clue_id, mode, state, started_at, last_used_at) "
        "SELECT md5(c.id::text), c.id, 'practice', 'solved', now(), now() FROM clues c "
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
    page.practice()
    used = last_used(store)  # 24 December
    due = used.replace(year=2027, month=3)

    clock.time = due - timedelta(seconds=1)
    assert connect_store(store.url, clock)[0]
    assert query(store, "SELECT count(*) FROM session_events") == [(1,)]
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
        saving.execute("UPDATE sessions SET last_used_at = %s", [clock()])
        worker.start()
        worker.join(0.5)
    worker.join()

    assert deleted == [0]
    assert query(store, "SELECT snapshot IS NOT NULL FROM sessions") == [(True,)]


def test_a_pruned_chat_leaves_the_servers_memory_too(
    page: SavedPage, store: Store, clock: Clock
) -> None:
    page.practice().replies(say("Here.")).turn("message", "old words")
    session = page.tutor.sessions[page.state["id"]]
    clock.forward(days=100)
    assert store.prune() > 0

    with session.lock:  # a turn is running: leave it be
        assert page.tutor.find(session.id) is session
    response = page.http.post(f"/api/sessions/{session.id}/turn", json={"action": "indicator"})
    assert response.status_code == 404 and session.id not in page.tutor.sessions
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
    assert page.http.get(f"/api/sessions/{page.state['id']}").status_code == 503


def test_without_a_database_a_solved_clue_is_not_offered_again(lexicon_path: Path) -> None:
    page = Page(ScriptedLLM([say("Yes.")] * 8), lexicon_path)
    page.practice().turn("guess", "marbles")

    assert page.practice(list(range(8))).state["practice"] == 1  # not 0, though all are seen
    for session in page.tutor.sessions.values():
        session.finished = True
    for number, clue in enumerate(practice_clues()):
        page.tutor.sessions[str(number)] = Session(clue.clue, clue.enumeration, finished=True)
    response = page.http.post("/api/practice", json={"seen": []})
    assert response.status_code == 422 and response.json()["detail"] == NOTHING_LEFT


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
        response = page.http.post(
            f"/api/sessions/{page.state['id']}/turn", json={"action": action}
        ).json()
        assert response["messages"][-1]["text"] == "Here."
        return str(response["warning"])

    page.state = page.http.post("/api/practice", json={}).json()
    assert page.state["saved"] is True
    page.turn("start")
    good, store.url = store.url, NOWHERE

    assert warned("indicator") == NOT_SAVING
    assert "couldn't save" in caplog.text
    assert page.http.get("/api/info").json() == {"warning": NOT_SAVING}
    assert page.http.get("/api/progress").status_code == 503
    again = restarted(page, lexicon_path, store)
    assert again.http.get(f"/api/sessions/{page.state['id']}").status_code == 503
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
    assert page.http.post("/api/practice", json={"seen": [0]}).status_code == 200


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
        "verdict": Verdict(answer="TREASON", status="pencilled", checks=[]),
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
        "history": [{"role": "user", "content": "hi"}],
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
    store.save(_record(session))

    again = restarted(page, lexicon_path, store).tutor.find(session.id)

    assert again and {n: getattr(again, n) for n in changed} == changed


def test_a_snapshot_from_another_version_starts_afresh(
    page: SavedPage, lexicon_path: Path, store: Store, caplog: pytest.LogCaptureFixture
) -> None:
    page.practice()
    query(store, "UPDATE sessions SET snapshot = snapshot - 'hints' RETURNING 1")

    again = restarted(page, lexicon_path, store)

    assert again.http.get(f"/api/sessions/{page.state['id']}").status_code == 404
    assert "can't restore" in caplog.text


def test_resuming_waits_for_a_running_turn_and_loads_once(
    page: SavedPage, lexicon_path: Path, store: Store
) -> None:
    page.practice()
    again = restarted(page, lexicon_path, store)
    session = again.tutor.find(page.state["id"])
    assert session
    assert again.tutor._add(Session("other", "1", id=session.id)) is session

    done: list[int] = []
    url = f"/api/sessions/{session.id}"
    with session.lock:
        worker = threading.Thread(target=lambda: done.append(again.http.get(url).status_code))
        worker.start()
        worker.join(0.5)
        assert not done
    worker.join()
    assert done == [200]


def test_a_better_answer_after_the_best_guess_is_not_a_reveal(
    page: SavedPage, store: Store
) -> None:
    session = page.tutor.own_clue("Senator arranged crime", "7")
    session.worksheet = Worksheet.model_validate(PROVEN | {"answer": "ATONERS"})
    session.started = True
    page.state = session.state()
    page.replies(say("My guess.")).turn("best_guess")
    page.replies(call("verify_parse", **PROVEN), say("Better.")).turn("message", "hmm?")

    assert query(store, "SELECT state FROM sessions") == [("playing",)]
    page.replies(say("Yes.")).turn("guess", "treason")  # they never saw this one
    assert query(store, "SELECT state FROM sessions") == [("solved",)]


def test_a_blog_clue_never_looks_like_a_built_in_position(page: SavedPage, store: Store) -> None:
    store.start(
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
        )
    )
    offered = [page.practice().state["practice"] for _ in range(9)]

    assert offered[:8] == list(range(8))  # built-ins by their place in the list
    assert offered[8] < 0


# --- schema changes ---


def test_a_migration_is_all_or_nothing_and_may_be_slow(
    empty_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = store_module._migrations()
    broken = {"002_broken.sql": b"CREATE TABLE half (id int); SELECT 1 / 0;"}
    monkeypatch.setattr(store_module, "_migrations", lambda: good | broken)
    with pytest.raises(StoreError):
        Store(empty_url).migrate()
    assert query(Store(empty_url), "SELECT to_regclass('half')::text") == [(None,)]

    slow = {"002_slow.sql": b"SELECT pg_sleep(2.5)"}  # longer than a chat may wait
    monkeypatch.setattr(store_module, "_migrations", lambda: good | slow)
    assert Store(empty_url).migrate() == ["002_slow.sql"]


def test_two_migrations_take_turns(empty_url: str) -> None:
    applied: list[list[str]] = []
    worker = threading.Thread(target=lambda: applied.append(Store(empty_url).migrate()))
    with psycopg.connect(empty_url, autocommit=True) as other:
        other.execute("SELECT pg_advisory_lock(hashtext('cryptic-tutor-migrate'))")
        worker.start()
        worker.join(0.5)
        assert not applied
    worker.join()
    assert applied == [["001_tutor.sql"]]
