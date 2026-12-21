"""Fixtures shared by several test files (pytest discovers this file automatically)."""

import sqlite3
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from cryptic_agent.lexicon.build import build_lexicon
from cryptic_agent.lexicon.sources import CRYPTICS, MOBY
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.lexicon.wordlist import UKACD_MEMBER

FAKE_UKACD = "\n".join(
    [
        "Copyright (c) 2009 J Ross Beresford",
        "All rights reserved.",
        "-" * 68,
        "a",
        "Aaron's rod",
        "eels",
        "no sweat",
        "pr�cis",  # an entry whose accent was lost upstream
        "",
        "senator",
        "treason",
        "Verdi",
    ]
)


@pytest.fixture
def fake_ukacd_zip(tmp_path: Path) -> Path:
    """A miniature copy of the UKACD archive, laid out like the real one."""
    path = tmp_path / "ccxxv-0.1.4.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(UKACD_MEMBER, FAKE_UKACD)
    return path


# --- a miniature lexicon built from tiny copies of the real sources ---


GUARDIAN_1 = "https://fifteensquared.net/guardian-1/"
GUARDIAN_2 = "https://fifteensquared.net/guardian-2/"
TIMES_1 = "https://times.example/1/"
TIMES_2 = "https://times.example/2/"  # the only evidence for CAR + PET = CARPET
TIMES_3 = "https://times.example/3/"  # the only evidence for a rival, CAR MAT

# rowid, clue, answer, definition, source_url
CLUES = [
    (1, "Love god's sparkling rose (4)", "EROS", "Love god", GUARDIAN_1),
    (2, "Love god in hero's tale (4)", "EROS", "Love god", GUARDIAN_2),
    (3, "Statue of love god (4)", "EROS", "love god", TIMES_1),
    (4, "Ruined a sculpture (4)", "WREN", "Ruined/a sculpture", TIMES_1),
    (5, "See 2 (5)", "PRECIS", "2", GUARDIAN_1),  # cross-reference: not a definition
    (6, "Summary of new car spice (6)", "PRÉCIS", "Summary", GUARDIAN_2),
    (7, "No answer recorded (5)", None, None, TIMES_1),
    (8, "Underlay goes below this floor covering (6)", "CARPET", "floor covering", TIMES_2),
    (9, "Vehicle in scary film (3)", "CAR", "Vehicle", TIMES_2),
    (10, "Motor race has no finish, right? (3)", "CAR", "Motor", TIMES_2),
    (11, "Favourite kind of shop (3)", "PET", "Favourite", TIMES_2),
    (12, "Dear animal (3)", "PET", "Dear", TIMES_2),
    (13, "Floor covering for driver's feet (3,3)", "CAR MAT", "Floor covering", TIMES_3),
    (14, "Favourite rug (3)", "MAT", "Favourite", TIMES_3),
    (15, "Crime of a turncoat (7)", "TREASON", "Crime", TIMES_1),  # for the solver's tests
]
CHARADES = [  # clue_rowid, charade, answer
    (1, "sailor", "AB"),
    (2, "sailor", "AB"),
    (3, "sailor", "AB"),
    (4, "sailor", "SALT"),  # seen once: below the default min_support of 3
    (4, "a", "GR"),  # extraction noise, seen once
    (8, "banger", "CAR"),  # mined often enough, but from a single puzzle
    (9, "banger", "CAR"),
    (10, "banger", "CAR"),
]
INDICATORS = [  # clue_rowid, anagram, container, insertion, reversal
    (1, "sparkling", "", "", ""),
    (2, "", "", "in", ""),
    (3, "", "about", "", "about"),
    (4, "ruined/broken", "", "", ""),
]
MOBY_LINES = [
    "joyful,festive,glad,merry",
    "summary,precis,digest",
    # Links no past clue backs, for charades: enough for a rival, never for an answer.
    "automobile,car",
    "rug,carpet",
    "favourite,pal",
    "floor covering,carpal",
    "motor,carp",
    "dear,et",
]


def _write_cryptics_db(path: Path) -> None:
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE clues (rowid INTEGER PRIMARY KEY, clue TEXT, answer TEXT, definition TEXT,
            clue_number TEXT, puzzle_date TEXT, puzzle_name TEXT, source_url TEXT, source TEXT);
        CREATE TABLE charades_by_clue (clue_rowid INT, charade TEXT, answer TEXT);
        CREATE TABLE indicators_by_clue (clue_rowid INT PRIMARY KEY, alternation TEXT DEFAULT '',
            anagram TEXT DEFAULT '', container TEXT DEFAULT '', deletion TEXT DEFAULT '',
            hidden TEXT DEFAULT '', homophone TEXT DEFAULT '', insertion TEXT DEFAULT '',
            reversal TEXT DEFAULT '');
        """
    )
    con.executemany(
        "INSERT INTO clues (rowid, clue, answer, definition, source_url, source) "
        "VALUES (?, ?, ?, ?, ?, 'test')",
        CLUES,
    )
    con.executemany("INSERT INTO charades_by_clue VALUES (?, ?, ?)", CHARADES)
    con.executemany(
        "INSERT INTO indicators_by_clue (clue_rowid, anagram, container, insertion, reversal) "
        "VALUES (?, ?, ?, ?, ?)",
        INDICATORS,
    )
    con.commit()
    con.close()


@pytest.fixture
def guardian_urls() -> list[str]:
    """Two puzzles that both contain a "Love god -> EROS" clue."""
    return [GUARDIAN_1, GUARDIAN_2]


@pytest.fixture
def lexicon_path(tmp_path: Path, fake_ukacd_zip: Path) -> Path:
    # fake_ukacd_zip already lives in tmp_path under UKACD's real filename.
    (tmp_path / MOBY.filename).write_text("\r\n".join(MOBY_LINES), encoding="latin-1")
    _write_cryptics_db(tmp_path / CRYPTICS.filename)
    return build_lexicon(tmp_path, tmp_path / "lexicon.sqlite").path


@pytest.fixture
def lexicon(lexicon_path: Path) -> Iterator[Lexicon]:
    lx = Lexicon(lexicon_path)
    yield lx
    lx.close()
