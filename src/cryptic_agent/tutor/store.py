"""The tutor's memory in Postgres, and the only module that holds SQL.

Reads raise StoreError. Writes made during a chat (start, save, log) only log a failure:
a database problem must never cost the user their turn. After a write can't reach the database
it is left alone for a while, so an outage doesn't slow every turn. One connection per
operation, so it works from any thread and recovers by itself when the database comes back.
"""

import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from importlib import resources
from typing import Any, Literal

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.models import normalize_answer, normalize_phrase
from cryptic_agent.tutor.practice import PracticeClue, practice_clues

logger = logging.getLogger(__name__)

MIN_PLAYED = 5  # clues of a technique before shares are shown, or practice leans on them
STATEMENT_TIMEOUT = "-c statement_timeout=2000"  # no turn may hang on a lock
REST = timedelta(seconds=30)  # no writes for this long after the database didn't answer
UNREACHABLE = (
    "I can't reach the database, so nothing will be saved: this chat is kept in memory only."
)
NOT_SAVING = (
    "I couldn't save to the database just now, so some of this chat may not be kept. I'll keep "
    "trying."
)
NOT_MIGRATED = (
    "The database isn't set up, so nothing will be saved. Run cryptic-agent db migrate, then "
    "start the chat again."
)

MadeBy = Literal["builtin", "blogger", "solver", "tutor"]
Kind = Literal["message", "tap", "guess", "tool", "reveal"]


class StoreError(Exception):
    """The database could not be read or written."""


class Parse(BaseModel):
    worksheet: Worksheet
    made_by: MadeBy
    status: Literal["known", "pencilled", "unsure"]


class Record(BaseModel):
    """A session as it is saved."""

    id: str
    clue: str
    enumeration: str
    answer: str | None  # only once the parse is known
    mode: Literal["practice", "own clue"]
    state: str
    hints_used: list[str]
    wrong_guesses: int
    parse: Parse | None
    snapshot: dict[str, Any]


@dataclass(frozen=True)
class Event:
    kind: Kind
    payload: dict[str, Any]
    tokens: int | None = None


class Pick(BaseModel):
    """A clue chosen for practice."""

    clue_id: int
    clue: str
    enumeration: str
    worksheet: Worksheet
    made_by: MadeBy


class Struggle(BaseModel):
    """Clues of one technique: each clue counts once, however often it was played."""

    technique: str
    played: int
    alone: int  # solved without any hint
    needed: int  # asked for the indicator, or revealed, where there was one
    indicated: bool  # any of these clues had an indicator to need
    revealed: int
    shares: bool  # enough clues for shares to mean something


# Per clue and technique, then per technique. Only parses we are sure of name a technique.
STRUGGLES = """
WITH per_clue AS (
    SELECT s.clue_id, step ->> 'mechanism' AS technique,
           bool_or(s.state = 'solved' AND s.hints_used = '{}') AS alone,
           bool_or(coalesce(step ->> 'indicator', '') <> '') AS indicated,
           bool_or(coalesce(step ->> 'indicator', '') <> ''
                   AND ('indicator' = ANY (s.hints_used) OR s.state = 'revealed')) AS needed,
           bool_or(s.state = 'revealed') AS revealed
    FROM sessions s
    JOIN parses p ON p.id = s.parse_id AND p.status = 'known'
    CROSS JOIN LATERAL jsonb_array_elements(p.worksheet -> 'wordplay') AS step
    WHERE step ->> 'mechanism' <> 'other'
      -- an open clue must not show in the counts: they would name its technique
      AND s.state NOT IN ('opened', 'playing')
    GROUP BY s.clue_id, technique
), struggles AS (
    SELECT technique,
           count(*) AS played,
           count(*) FILTER (WHERE alone) AS alone,
           count(*) FILTER (WHERE needed) AS needed,
           bool_or(indicated) AS indicated,
           count(*) FILTER (WHERE revealed) AS revealed,
           count(*) >= %(min_played)s AS shares
    FROM per_clue
    GROUP BY technique
)
"""

# Never played first, then not solved and untouched for two weeks; never one that was solved.
# Only opening a clue isn't playing it, but the longest unopened goes first.
NEXT_PRACTICE = (
    STRUGGLES
    + """
SELECT c.id AS clue_id, c.text AS clue, c.enumeration, p.worksheet, p.made_by
FROM clues c
JOIN LATERAL (
    SELECT worksheet, made_by FROM parses
    WHERE clue_id = c.id AND status = 'known' AND made_by IN ('builtin', 'blogger')
    ORDER BY id DESC LIMIT 1
) p ON true
CROSS JOIN LATERAL (
    SELECT max(last_used_at) FILTER (WHERE state <> 'opened') AS last_used,
           max(last_used_at) FILTER (WHERE state = 'opened') AS opened,
           bool_or(state = 'solved') AS solved
    FROM sessions WHERE clue_id = c.id
) h
WHERE h.solved IS NOT TRUE
  AND (h.last_used IS NULL OR h.last_used < %(now)s - interval '14 days')
ORDER BY h.last_used IS NOT NULL,
         h.opened NULLS FIRST,
         (SELECT max(greatest(needed, revealed)::float / played)
          FROM jsonb_array_elements(p.worksheet -> 'wordplay') AS step
          JOIN struggles ON technique = step ->> 'mechanism' AND shares) DESC NULLS LAST,
         c.id
LIMIT 1
"""
)


class Store:
    def __init__(self, url: str, now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self.url = url
        self.now = now
        self.failed = False  # the last write didn't happen
        self._rest_until: datetime | None = None

    @contextmanager
    def _db(self, options: str = STATEMENT_TIMEOUT) -> Iterator[psycopg.Connection[dict[str, Any]]]:
        """One transaction: committed at the end, rolled back on an error."""
        try:
            with psycopg.connect(
                self.url, connect_timeout=2, options=options, row_factory=dict_row
            ) as conn:
                yield conn
        except (psycopg.Error, UnicodeError) as exc:
            raise StoreError(str(exc).strip()) from exc

    def _resting(self) -> bool:
        return self._rest_until is not None and self.now() < self._rest_until

    def _write(self, work: Callable[[psycopg.Connection[dict[str, Any]]], None]) -> None:
        if self._resting():
            return
        try:
            with self._db() as conn:
                work(conn)
        except StoreError as exc:
            logger.warning("couldn't save to the database: %s", exc)
            self.failed = True
            if isinstance(exc.__cause__, psycopg.OperationalError):  # down or stuck
                self._rest_until = self.now() + REST
        else:
            self.failed = False

    # --- schema and upkeep ---

    def pending(self) -> list[str]:
        """Migrations not applied yet, in order."""
        with self._db() as conn:
            done: set[str] = set()
            if _one(conn, "SELECT to_regclass('schema_migrations') AS found")["found"]:
                done = {r["name"] for r in conn.execute("SELECT name FROM schema_migrations")}
        return sorted(name for name in _migrations() if name not in done)

    def migrate(self) -> list[str]:
        """Apply what is pending, each file in its own transaction. Returns their names."""
        applied = []
        with self._db(options="") as conn:  # a migration may rightly take long
            conn.autocommit = True
            conn.execute("SELECT pg_advisory_lock(hashtext('cryptic-tutor-migrate'))")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
            )
            done = {r["name"] for r in conn.execute("SELECT name FROM schema_migrations")}
            for name, script in sorted(_migrations().items()):
                if name in done:
                    continue
                with conn.transaction():
                    conn.execute(script)
                    conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", [name])
                applied.append(name)
        return applied

    def prune(self) -> int:
        """Forget the chats of sessions last used over 3 months ago; keep the sessions.
        Returns how many events were deleted."""
        with self._db() as conn:
            # Updating first locks the rows, so a chat saved meanwhile keeps all of itself.
            old = conn.execute(
                "UPDATE sessions SET snapshot = NULL "
                "WHERE last_used_at < %s - interval '3 months' RETURNING id",
                [self.now()],
            ).fetchall()
            return conn.execute(
                "DELETE FROM session_events WHERE session_id = ANY (%s)",
                [[row["id"] for row in old]],
            ).rowcount

    def pruned(self, session_id: str) -> bool:
        """Has this session's chat been forgotten? False when the database can't say."""
        if self._resting():
            return False
        try:
            with self._db() as conn:
                query = "SELECT 1 FROM sessions WHERE id = %s AND snapshot IS NULL"
                return conn.execute(query, [session_id]).fetchone() is not None
        except StoreError:
            return False

    def load_practice(self, clues: Sequence[PracticeClue]) -> None:
        with self._db() as conn:
            for clue in clues:
                parse = Parse(worksheet=clue.worksheet, made_by="builtin", status="known")
                clue_id = _clue(conn, clue.clue, clue.enumeration, clue.worksheet.answer)
                _parse(conn, clue_id, parse)

    # --- a chat ---

    def start(self, record: Record) -> None:
        """Save a new session; any other one still being played has been left."""

        def work(conn: psycopg.Connection[dict[str, Any]]) -> None:
            conn.execute("UPDATE sessions SET state = 'left' WHERE state = 'playing'")
            self._upsert(conn, record)

        self._write(work)

    def save(self, record: Record, events: Sequence[Event] = ()) -> None:
        def work(conn: psycopg.Connection[dict[str, Any]]) -> None:
            self._upsert(conn, record)
            for event in events:
                _event(conn, record.id, event)

        self._write(work)

    def log(self, session_id: str, event: Event) -> None:
        self._write(lambda conn: _event(conn, session_id, event))

    def _upsert(self, conn: psycopg.Connection[dict[str, Any]], record: Record) -> None:
        clue_id = _clue(conn, record.clue, record.enumeration, record.answer)
        parse_id = _parse(conn, clue_id, record.parse) if record.parse else None
        conn.execute(
            """
            INSERT INTO sessions (id, clue_id, parse_id, mode, state, hints_used,
                                  wrong_guesses, started_at, last_used_at, snapshot)
            VALUES (%(id)s, %(clue_id)s, %(parse_id)s, %(mode)s, %(state)s, %(hints)s,
                    %(wrong)s, %(now)s, %(now)s, %(snapshot)s)
            ON CONFLICT (id) DO UPDATE SET
                parse_id = EXCLUDED.parse_id, state = EXCLUDED.state,
                hints_used = EXCLUDED.hints_used, wrong_guesses = EXCLUDED.wrong_guesses,
                last_used_at = EXCLUDED.last_used_at, snapshot = EXCLUDED.snapshot
            """,
            {
                "id": record.id,
                "clue_id": clue_id,
                "parse_id": parse_id,
                "mode": record.mode,
                "state": record.state,
                "hints": record.hints_used,
                "wrong": record.wrong_guesses,
                "now": self.now(),
                "snapshot": Jsonb(_clean(record.snapshot)),
            },
        )

    def load(self, session_id: str) -> dict[str, Any] | None:
        """The snapshot of a session that can still be resumed."""
        with self._db() as conn:
            row = conn.execute(
                "SELECT snapshot FROM sessions WHERE id = %s", [session_id]
            ).fetchone()
        return row["snapshot"] if row else None

    def transcript(self, session_id: str) -> list[dict[str, Any]]:
        """What was on the screen: tool calls never were, and may name the answer."""
        with self._db() as conn:
            rows = conn.execute(
                "SELECT payload FROM session_events WHERE session_id = %s AND kind <> 'tool' "
                "ORDER BY seq",
                [session_id],
            ).fetchall()
        return [row["payload"] for row in rows]

    # --- practice and progress ---

    def next_practice(self) -> Pick | None:
        """None: nothing to practise for now."""
        with self._db() as conn:
            row = conn.execute(
                NEXT_PRACTICE.encode(), {"min_played": MIN_PLAYED, "now": self.now()}
            ).fetchone()
        return Pick.model_validate(row) if row else None

    def struggles(self) -> list[Struggle]:
        query = STRUGGLES + "SELECT * FROM struggles ORDER BY played DESC, technique"
        with self._db() as conn:
            rows = conn.execute(query.encode(), {"min_played": MIN_PLAYED}).fetchall()
        return [Struggle.model_validate(row) for row in rows]


def connect_store(
    url: str, now: Callable[[], datetime] = lambda: datetime.now(UTC)
) -> tuple[Store | None, str]:
    """The store the chat starts with, or None and why it will run in memory."""
    store = Store(url, now)
    try:
        if store.pending():
            return None, NOT_MIGRATED
        store.load_practice(practice_clues())
        store.prune()
    except StoreError as exc:
        logger.warning("no database: %s", exc)
        return None, UNREACHABLE
    return store, ""


def _migrations() -> dict[str, bytes]:
    folder = resources.files("cryptic_agent.tutor").joinpath("migrations")
    return {f.name: f.read_bytes() for f in folder.iterdir() if f.name.endswith(".sql")}


def _clean(value: Any) -> Any:
    """Postgres can't store NUL characters, and a model can produce one."""
    if isinstance(value, str):
        return value.replace("\0", "")
    if isinstance(value, dict):
        return {_clean(k): _clean(v) for k, v in value.items()}
    return [_clean(v) for v in value] if isinstance(value, list) else value


def _one(
    conn: psycopg.Connection[dict[str, Any]], query: str, params: Sequence[Any] = ()
) -> dict[str, Any]:
    row = conn.execute(query.encode(), params).fetchone()
    assert row is not None
    return row


def _clue(
    conn: psycopg.Connection[dict[str, Any]], text: str, enumeration: str, answer: str | None
) -> int:
    """The id of this clue, added if it is new."""
    row = _one(
        conn,
        "INSERT INTO clues (text, text_key, enumeration, answer) VALUES (%s, %s, %s, %s) "
        "ON CONFLICT (text_key, enumeration) DO UPDATE "
        "SET answer = coalesce(clues.answer, EXCLUDED.answer) RETURNING id",
        [text, normalize_phrase(text), enumeration, answer],
    )
    return int(row["id"])


def _parse(conn: psycopg.Connection[dict[str, Any]], clue_id: int, parse: Parse) -> int:
    """The id of this parse of the clue, added with its facts if it is new."""
    sheet = parse.worksheet
    parse_id = int(
        _one(
            conn,
            "INSERT INTO parses (clue_id, worksheet, made_by, status) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (clue_id, made_by, md5(worksheet::text)) "
            "DO UPDATE SET status = EXCLUDED.status RETURNING id",
            [clue_id, Jsonb(_clean(sheet.model_dump())), parse.made_by, parse.status],
        )["id"]
    )
    checked_by = "builtin" if parse.made_by == "builtin" else "llm"
    if parse.made_by in ("solver", "tutor") and parse.status == "known":
        checked_by = "code"
    answer = normalize_answer(sheet.answer)
    facts = [("definition", d.text, answer) for d in sheet.definitions]
    for step in sheet.wordplay:
        facts.append(("indicator", step.indicator or "", step.mechanism))
        facts.append(("fodder", step.fodder, normalize_answer(step.produces)))
    for role, phrase, value in facts:
        if phrase and value:
            conn.execute(
                "INSERT INTO clue_facts (parse_id, role, phrase, value, checked_by) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                [parse_id, role, _clean(phrase), _clean(value), checked_by],
            )
    return parse_id


def _event(conn: psycopg.Connection[dict[str, Any]], session_id: str, event: Event) -> None:
    conn.execute(
        "INSERT INTO session_events (session_id, seq, kind, payload, tokens) "
        "SELECT %(session)s::text, coalesce(max(seq), 0) + 1, %(kind)s::text, "
        "%(payload)s::jsonb, %(tokens)s::integer "
        "FROM session_events WHERE session_id = %(session)s",
        {
            "session": session_id,
            "kind": event.kind,
            "payload": Jsonb(_clean(event.payload)),
            "tokens": event.tokens,
        },
    )
