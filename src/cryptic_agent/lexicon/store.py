"""Look things up in the built lexicon (see build.py), the way a solver draws on experience.

Each method answers one question a human asks while solving, and returns the
evidence with how many past clues back it, so the caller can tell a well-worn
convention from a one-off:

    definition_answers("sweet desserts", length=9)  what did this definition lead to before?
    synonyms("joyful", length=7)                    what does the thesaurus relate it to?
    abbreviations("sailor")                         which letters can this phrase stand for?
    indicator_types("cook")                         which mechanism does this word signal?
    setter_words("the setter")                      how can the clue's writer appear in it?
    define("gave up")                               what does the dictionary say it means?
    sounds("seen")                                  how is it said?

`exclude_urls` removes evidence mined from specific puzzles, so an evaluation
never lets the solver look up the very clue it is being tested on.
"""

import re
import sqlite3
from collections.abc import Collection
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path

from cryptic_agent import config
from cryptic_agent.lexicon.reference import BRITISH, pronunciation_key
from cryptic_agent.models import normalize_phrase


class LexiconNotFoundError(RuntimeError):
    """The lexicon database has not been built yet."""


class LexiconOutdatedError(LexiconNotFoundError):
    """The lexicon was built without the tables this lookup needs."""


# The cryptics dataset's mechanism names -> ours (see agent/worksheet.py Mechanism).
WORDPLAY_NAMES = {
    "anagram": "anagram",
    "container": "container",
    "insertion": "container",  # A in B and B around A are the same mechanism
    "deletion": "deletion",
    "hidden": "hidden_word",
    "homophone": "homophone",
    "reversal": "reversal",
    "alternation": "alternation",  # odd/even letters
}


@dataclass(frozen=True)
class Evidence:
    """A candidate (answer, letters or mechanism) and how many past clues support it."""

    value: str
    support: int
    curated: bool = False


@dataclass(frozen=True)
class Entry:
    """One dictionary entry: a single meaning, with the words that share it."""

    id: str  # stable for the pinned dictionary, e.g. "n-08802737"
    pos: str  # "noun", "verb", "adjective" or "adverb"
    lemma: str  # the form it was found under: "scenes" is found under "scene"
    gloss: str  # exactly as stored, usage examples included, so quotes can be checked
    synonyms: tuple[str, ...]  # every word of the entry


@dataclass(frozen=True)
class Pronunciation:
    sounds: str  # IPA without stress, one space between sounds: "s iː n"
    accent: str  # "British", or "American" as the fallback


_POS_NAMES = {"n": "noun", "v": "verb", "a": "adjective", "r": "adverb"}

# WordNet's rules for regular endings, by part of speech: (ending, replacement).
# Irregular forms (ran, mice, happier, stopped) come from its exception lists.
_ENDINGS = {
    "n": [("s", ""), ("ses", "s"), ("xes", "x"), ("zes", "z"), ("ches", "ch"), ("shes", "sh"),
          ("men", "man"), ("ies", "y")],
    "v": [("s", ""), ("ies", "y"), ("es", "e"), ("es", ""), ("ed", "e"), ("ed", ""),
          ("ing", "e"), ("ing", "")],
    "a": [("er", ""), ("er", "e"), ("est", ""), ("est", "e")],
}  # fmt: skip


def _stems(word: str, pos: str) -> set[str]:
    """What `word` could be an inflection of, as that part of speech."""
    stems = set()
    for ending, replacement in _ENDINGS.get(pos, []):
        if ending == "s" and word.endswith("ss"):  # "boss" is no plural of "bos"
            continue
        rest = word.removesuffix(ending)
        # "bed" is not "be" + -d, nor "sing" "se" + -ing: what is left must look like a stem.
        if rest != word and len(rest) > 1 and re.search("[aeiouy]", rest):
            stems.add(rest + replacement)
    return stems


# How the clue's writer can stand in for I, me or my. Kept apart from abbreviations:
# these work only because of who is speaking, so a check must be able to tell.
_SETTER_NAMES = (
    "setter", "the setter", "this setter", "your setter", "compiler", "the compiler",
    "this compiler", "your compiler", "this writer", "the writer", "yours truly",
)  # fmt: skip
# What may follow a name. Apostrophes are dropped, as normalize_phrase drops them.
_SETTER_ENDINGS = {
    "": ("I", "ME"),
    "'s": ("MY", "MINE", "IM", "IVE"),  # owns, "is" or "has"
    " is": ("IM",),
    " has": ("IVE",),
    "'d": ("ID",),
    " would": ("ID",),
    " had": ("ID",),
    "'ll": ("ILL",),
    " will": ("ILL",),
}
_SETTER_WORDS = {
    normalize_phrase(name + ending): words
    for name in _SETTER_NAMES
    for ending, words in _SETTER_ENDINGS.items()
}

# Short forms of two words: the dictionary has no entry for them, and dropping the
# apostrophe would find another word ("we'll" -> well, "can't" -> cant).
_CONTRACTION = re.compile(
    r"(n't|'(ll|re|ve|m|d))\b"
    r"|\b(he|she|it|that|what|who|where|there|here|how|let)'s\b"
)


@cache
def curated_indicators() -> dict[str, tuple[str, ...]]:
    """Hand-checked indicators for mechanisms the mined data lacks (e.g. acrostics)."""
    text = (
        resources.files("cryptic_agent.lexicon")
        .joinpath("data/indicators.tsv")
        .read_text(encoding="utf-8")
    )
    found: dict[str, list[str]] = {}
    for line in text.splitlines():
        if line.strip() and not line.startswith("#"):
            phrase, mechanism = line.split("\t")
            found.setdefault(normalize_phrase(phrase), []).append(mechanism.strip())
    return {phrase: tuple(mechanisms) for phrase, mechanisms in found.items()}


def url_variants(url: str) -> set[str]:
    """Every equivalent spelling of a URL, so excluding a puzzle can't silently miss.

    The cryptics dataset stores 'https://www.fifteensquared.net/...' while the API
    we scrape returns 'https://fifteensquared.net/...': without this, an evaluation
    of an older Guardian clue would not hide the clue's own explanation.
    """
    core = re.sub(r"^https?://(www\.)?", "", url.strip()).rstrip("/")
    # As stored, too: some sources have a file path ("nytimes/....puz"), not a URL.
    return {url} | {
        f"{scheme}://{www}{core}{slash}"
        for scheme in ("http", "https")
        for www in ("", "www.")
        for slash in ("", "/")
    }


def default_path() -> Path:
    return config.lexicon_dir() / "lexicon.sqlite"


class Lexicon:
    def __init__(self, path: Path | None = None) -> None:
        path = path or default_path()
        if not path.exists():
            raise LexiconNotFoundError(
                f"lexicon not found at {path}. Run: uv run cryptic-agent ingest"
            )
        self._path = path
        self._con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)

    def close(self) -> None:
        self._con.close()

    def _excluding(self, exclude_urls: Collection[str]) -> tuple[str, list[str]]:
        if not exclude_urls:
            return "", []
        urls = sorted({variant for url in exclude_urls for variant in url_variants(url)})
        marks = ",".join("?" * len(urls))
        return (
            f" AND clue_ref NOT IN (SELECT id FROM clue_refs WHERE source_url IN ({marks}))",
            urls,
        )

    def definition_answers(
        self, phrase: str, *, length: int | None = None, exclude_urls: Collection[str] = ()
    ) -> list[Evidence]:
        """Answers this definition led to in past clues, most frequent first."""
        sql = "SELECT answer, COUNT(*) FROM definitions WHERE phrase = ?"
        params: list[object] = [normalize_phrase(phrase)]
        if length is not None:
            sql += " AND length = ?"
            params.append(length)
        extra_sql, extra = self._excluding(exclude_urls)
        rows = self._con.execute(
            sql + extra_sql + " GROUP BY answer ORDER BY COUNT(*) DESC, answer", params + extra
        )
        return [Evidence(answer, n) for answer, n in rows]

    def synonyms(self, phrase: str, *, length: int | None = None) -> list[str]:
        """Thesaurus terms related to `phrase`, as answer letters, alphabetical."""
        sql = "SELECT term FROM thesaurus WHERE phrase = ?"
        params: list[object] = [normalize_phrase(phrase)]
        if length is not None:
            sql += " AND length = ?"
            params.append(length)
        return [term for (term,) in self._con.execute(sql + " ORDER BY term", params)]

    def abbreviations(
        self, phrase: str, *, min_support: int = 3, exclude_urls: Collection[str] = ()
    ) -> list[Evidence]:
        """Letters `phrase` can stand for, e.g. sailor -> AB, TAR.

        Curated entries always count; mined ones only if seen in `min_support`+ clues,
        which filters the dataset's extraction noise (e.g. "a" -> GR).
        """
        extra_sql, extra = self._excluding(exclude_urls)
        rows = self._con.execute(
            "SELECT letters, SUM(curated = 0), MAX(curated) FROM abbreviations "
            "WHERE phrase = ? AND (curated = 1 OR clue_ref IS NOT NULL" + extra_sql + ") "
            "GROUP BY letters HAVING MAX(curated) = 1 OR SUM(curated = 0) >= ? "
            "ORDER BY MAX(curated) DESC, SUM(curated = 0) DESC, letters",
            [normalize_phrase(phrase), *extra, min_support],
        )
        return [Evidence(letters, n, bool(curated)) for letters, n, curated in rows]

    def indicator_types(self, phrase: str, *, exclude_urls: Collection[str] = ()) -> list[Evidence]:
        """Mechanisms this phrase has signalled, most frequent first, in our type names."""
        extra_sql, extra = self._excluding(exclude_urls)
        counts: dict[str, int] = {}
        for wordplay, n in self._con.execute(
            "SELECT wordplay, COUNT(*) FROM indicators WHERE phrase = ?"
            + extra_sql
            + " GROUP BY wordplay",
            [normalize_phrase(phrase), *extra],
        ):
            name = WORDPLAY_NAMES.get(wordplay, wordplay)
            counts[name] = counts.get(name, 0) + n
        mined = [Evidence(t, n) for t, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
        curated = [
            Evidence(mechanism, 0, curated=True)
            for mechanism in curated_indicators().get(normalize_phrase(phrase), ())
            if mechanism not in counts
        ]
        return mined + curated

    def setter_words(self, phrase: str) -> list[str]:
        """Letters a mention of the clue's writer can give: "the setter" -> I, ME."""
        text = normalize_phrase(phrase)
        return list(_SETTER_WORDS.get(text, ()))

    def _require(self, table: str) -> None:
        if not self._con.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
        ).fetchone():
            raise LexiconOutdatedError(
                f"the lexicon at {self._path} has no {table}. Run: uv run cryptic-agent ingest"
            )

    def define(self, phrase: str) -> list[Entry]:
        """Dictionary entries for a word or phrase, numbered by their place in the list.

        The phrase as written comes first, then what it may be a plural, verb form or
        comparative of; within each, nouns, verbs, adjectives, then adverbs. A word's
        senses of one kind come most often counted first where WordNet has counts, and
        in the dictionary's order otherwise. In a phrase the first or last word may be
        inflected ("gave up", "post offices"). A possessive is looked up without its 's;
        a contraction ("I'll") has no entries.
        """
        self._require("entries")
        written = phrase.lower().replace("’", "'")
        if _CONTRACTION.search(written):
            return []
        text = normalize_phrase(written)
        # "bird's-eye" is a headword with its s; "king's" is just the king's.
        if not (" " in text and self._is_headword(text)):
            text = normalize_phrase(re.sub(r"'s\b", "", written))
        words = text.split()
        if not words:
            return []

        lookups: list[tuple[str, str]] = [(text, pos) for pos in _POS_NAMES]
        for pos in _POS_NAMES:
            bases: set[str] = set()
            for i in {0, len(words) - 1}:
                irregular = self._con.execute(
                    "SELECT lemma FROM inflections WHERE form = ? AND pos = ?", (words[i], pos)
                )
                for stem in _stems(words[i], pos) | {lemma for (lemma,) in irregular}:
                    bases.add(" ".join([*words[:i], stem, *words[i + 1 :]]))
            lookups += [(base, pos) for base in sorted(bases - {text})]

        entries: dict[str, Entry] = {}
        for lemma, pos in lookups:
            for id_, gloss, synonyms in self._con.execute(
                "SELECT e.id, e.gloss, e.synonyms FROM senses s "
                "JOIN entries e ON e.id = s.entry_id "
                "WHERE s.phrase = ? AND s.pos = ? ORDER BY s.rank",
                (lemma, pos),
            ):
                entries.setdefault(
                    id_, Entry(id_, _POS_NAMES[pos], lemma, gloss, tuple(synonyms.split("\t")))
                )
        return list(entries.values())

    def _is_headword(self, text: str) -> bool:
        found = self._con.execute("SELECT 1 FROM senses WHERE phrase = ?", (text,)).fetchone()
        return found is not None

    def sounds(self, word: str) -> list[Pronunciation]:
        """Every known pronunciation, British ones first; empty if there is none."""
        self._require("pronunciations")
        rows = self._con.execute(
            "SELECT sounds, accent FROM pronunciations WHERE word = ? ORDER BY accent != ?, rowid",
            (pronunciation_key(word), BRITISH),
        )
        return [Pronunciation(sounds, accent) for sounds, accent in rows]

    def clue_urls(self, clues: Collection[str]) -> dict[str, set[str]]:
        """Where each of these clue texts was printed, keyed by its normalised text.

        shortcut: reads every past clue (about 7 s), as their text has no index. Call it
        once per run; store and index the normalised text if live solving ever needs it.
        """
        urls: dict[str, set[str]] = {normalize_phrase(clue): set() for clue in clues}
        for clue, url in self._con.execute("SELECT clue, source_url FROM clue_refs"):
            text = normalize_phrase(re.sub(r"\(\d[^()]*\)?\W*$", "", clue or ""))  # no "(5,2)"
            if text in urls and url:
                urls[text].add(url)
        return urls

    def extra_words(self) -> list[str]:
        """Words to add to the dictionary: well-attested past answers and repaired UKACD entries."""
        return [word for (word,) in self._con.execute("SELECT word FROM words")]
