"""The dictionary, the pronunciations and the setter table, from tiny made-up sources."""

import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from cryptic_agent.lexicon.build import build_lexicon, read_curated_abbreviations
from cryptic_agent.lexicon.reference import arpabet_to_ipa, pronunciation_key
from cryptic_agent.lexicon.sources import BRITFONE, CMUDICT, OEWN
from cryptic_agent.lexicon.store import (
    Entry,
    Lexicon,
    LexiconNotFoundError,
    LexiconOutdatedError,
    Pronunciation,
)

HEADER = "  1 licence text, indented as in the real files\n"
# offset, lexicographer file, type, word count (hex), words with ids, pointer count | gloss
WORDNET = {
    "data.noun": [
        '00000001 03 n 01 scene 0 000 | a place where something happens; "the scene of it"  ',
        "00000002 03 n 02 post_office 0 PO 0 000 | a building for letters",
    ],
    "data.verb": [
        "00000003 29 v 02 give_up 0 quit 0 000 | stop trying",
        "00000004 29 v 01 run 0 000 | move fast on foot",
        "00000005 29 v 01 be 0 000 | exist",
        "00000006 29 v 01 bake 0 000 | cook in an oven",
    ],
    "data.adj": [
        "00000007 00 a 01 happy 0 000 | feeling joy",
        "00000008 00 s 01 galore(ip) 0 000 | in great numbers",
    ],
    "data.adv": ["00000009 02 r 01 well 0 000 | in a good way"],
    # lemma pos senses pointer-count pointers... senses tagged offsets
    "index.noun": [
        "scene n 1 1 @ 1 0 00000001",
        "post_office n 1 0 1 0 00000002",
    ],
    "index.verb": [
        "give_up v 1 0 1 0 00000003",
        "run v 1 0 1 0 00000004",
        "be v 1 0 1 0 00000005",
        "bake v 1 0 1 0 00000006",
    ],
    "index.adj": ["happy a 1 0 1 0 00000007", "galore a 1 0 1 0 00000008"],
    "index.adv": ["well r 1 0 1 0 00000009"],
    "noun.exc": [],
    "verb.exc": ["ran run", "gave give"],
    "adj.exc": ["happier happy"],
    "adv.exc": ["better well"],
}
BRITISH_LINES = ["SCENE, s ˈiː n", "SEEN, s ˈiː n", "SAW, s ˈɔː", "I'LL, ˈaɪ l", "ILL, ˈɪ l"]
AMERICAN_LINES = [
    "seen S IY1 N",
    "sore S AO1 R",
    "saw S AO1",
    "saw(2) S AO1",
    "water W AO1 T ER0 # a comment",
]


@pytest.fixture
def sources(tmp_path: Path, lexicon_path: Path) -> Path:
    """The conftest sources plus the three optional ones, in the same folder."""
    with zipfile.ZipFile(tmp_path / OEWN.filename, "w") as archive:
        for name, lines in WORDNET.items():
            archive.writestr(f"english_wordnet/{name}", HEADER + "\n".join(lines))
    (tmp_path / BRITFONE.filename).write_text("\n".join(BRITISH_LINES), encoding="utf-8")
    (tmp_path / CMUDICT.filename).write_text("\n".join(AMERICAN_LINES), encoding="utf-8")
    return tmp_path


@pytest.fixture
def full(sources: Path) -> Iterator[Lexicon]:
    lexicon = Lexicon(build_lexicon(sources, sources / "full.sqlite").path)
    yield lexicon
    lexicon.close()


def ids(entries: list[Entry]) -> list[str]:
    return [e.id for e in entries]


def test_define_returns_entries_exactly_as_stored(full: Lexicon) -> None:
    assert full.define("Scene") == [
        Entry(
            "n-00000001",
            "noun",
            "scene",
            'a place where something happens; "the scene of it"',
            ("scene",),
        )
    ]


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("scenes", ["n-00000001"]),  # plural
        ("baked", ["v-00000006"]),  # past, regular
        ("baking", ["v-00000006"]),
        ("ran", ["v-00000004"]),  # past, irregular
        ("being", ["v-00000005"]),
        ("happier", ["a-00000007"]),
        ("happiest", []),  # irregular, and this tiny list lacks it
        ("better", ["r-00000009"]),
        ("gave up", ["v-00000003"]),  # first word inflected
        ("post offices", ["n-00000002"]),  # last word inflected
        ("galore", ["a-00000008"]),  # "satellite" adjectives are adjectives
        ("bed", []),  # not the past of "be"
        ("zzz", []),
        ("", []),
    ],
)
def test_define_handles_inflections_and_phrases(
    full: Lexicon, phrase: str, expected: list[str]
) -> None:
    assert ids(full.define(phrase)) == expected


def test_entry_words_are_listed_without_markers(full: Lexicon) -> None:
    assert full.define("quit") == []  # the index decides what is a headword
    assert full.define("give up")[0].synonyms == ("give up", "quit")
    assert full.define("galore")[0].synonyms == ("galore",)


def test_homophones_share_a_pronunciation_british_first(full: Lexicon) -> None:
    assert full.sounds("scene") == [Pronunciation("s iː n", "British")]
    assert full.sounds("Seen!") == [
        Pronunciation("s iː n", "British"),
        Pronunciation("s iː n", "American"),
    ]


def test_american_is_the_fallback_in_the_same_notation(full: Lexicon) -> None:
    assert full.sounds("sore") == [Pronunciation("s ɔː ɹ", "American")]
    assert full.sounds("water") == [Pronunciation("w ɔː t ə ɹ", "American")]
    assert full.sounds("saw")[1:] == [Pronunciation("s ɔː", "American")]  # variants merged
    assert full.sounds("nonesuch") == []


def test_apostrophes_keep_words_apart(full: Lexicon) -> None:
    assert [p.sounds for p in full.sounds("I’ll")] == ["aɪ l"]
    assert [p.sounds for p in full.sounds("ill")] == ["ɪ l"]
    assert pronunciation_key("Ice-cream") == "ice cream"


def test_arpabet_conversion() -> None:
    assert arpabet_to_ipa(["AH0", "B", "AH1", "V", "ER1", "IY0"]) == "ə b ɐ v ɜː ɹ i"


def test_a_lexicon_built_without_the_new_sources_says_to_rerun_ingest(
    lexicon: Lexicon,
) -> None:
    for lookup in (lexicon.define, lexicon.sounds):
        with pytest.raises(LexiconOutdatedError, match="cryptic-agent ingest"):
            lookup("scene")
    assert issubclass(LexiconOutdatedError, LexiconNotFoundError)
    assert lexicon.definition_answers("love god")  # the old lookups still work


def test_one_pronunciation_source_is_enough(sources: Path) -> None:
    (sources / BRITFONE.filename).unlink()
    lx = Lexicon(build_lexicon(sources, sources / "partial.sqlite").path)

    assert lx.sounds("seen") == [Pronunciation("s iː n", "American")]
    lx.close()


def test_setter_words_are_kept_apart_from_abbreviations(lexicon: Lexicon) -> None:
    assert lexicon.setter_words("This writer") == ["I", "ME"]
    assert lexicon.setter_words("the setter's") == ["MY", "MINE", "IM", "IVE"]
    assert lexicon.setter_words("setter would") == ["ID"]
    assert lexicon.setter_words("setter will") == ["ILL"]
    assert lexicon.setter_words("sailor") == []
    assert lexicon.abbreviations("this writer") == []


def test_new_standard_abbreviations() -> None:
    pairs = set(read_curated_abbreviations())

    assert {("over", "O"), ("hotel", "H"), ("quietly", "P"), ("uniform", "U")} <= pairs
    assert {("x ray", "X"), ("zulu", "Z"), ("note", "G"), ("500", "D"), ("100", "C")} <= pairs
