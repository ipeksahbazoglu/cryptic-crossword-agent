"""The dictionary, the pronunciations and the setter table, from tiny made-up sources."""

import re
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
        "00000010 03 n 01 man 0 000 | an island",
        "00000011 03 n 01 man 1 000 | an adult male",
        "00000012 03 n 01 man 2 000 | a piece in a board game",
        "00000013 03 n 0a a 0 b 0 c 0 d 0 e 0 f 0 g 0 h 0 i 0 j 0 000 | ten words",
        "00000014 03 n 01 as 0 000 | arsenic",
        "00000015 03 n 01 ass 0 000 | a donkey",
        "00000016 03 n 01 ill 0 000 | a trouble",
        "00000017 03 n 01 well 0 000 | a deep hole",
        "00000018 03 n 01 cant 0 000 | jargon",
        "00000019 03 n 01 king 0 000 | a monarch",
        "00000020 03 n 01 kings 0 000 | a book",
        "00000021 03 n 01 bird's_eye 0 000 | a small flower",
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
        "man n 3 0 3 0 00000010 00000011 00000012",
        "a n 1 0 1 0 00000013",
        "as n 1 0 1 0 00000014",
        "ass n 1 0 1 0 00000015",
        "ill n 1 0 1 0 00000016",
        "well n 1 0 1 0 00000017",
        "cant n 1 0 1 0 00000018",
        "king n 1 0 1 0 00000019",
        "kings n 1 0 1 0 00000020",
        "bird's_eye n 1 0 1 0 00000021",
    ],
    "index.verb": [
        "give_up v 1 0 1 0 00000003",
        "run v 1 0 1 0 00000004",
        "be v 1 0 1 0 00000005",
        "bake v 1 0 1 0 00000006",
    ],
    "index.adj": ["happy a 1 0 1 0 00000007", "galore a 1 0 1 0 00000008"],
    "index.adv": ["well r 1 0 1 0 00000009"],
    # sense key, offset, then numbers we don't read. The count is in cntlist.rev.
    "index.sense": [
        "man%1:15:00:: 00000010 1 0",
        "man%1:18:00:: 00000011 2 0",
        "man%1:06:00:: 00000012 3 0",
    ],
    "cntlist.rev": ["man%1:06:00:: 2 4", "man%1:18:00:: 1 749", "gone%1:00:00:: 1 9"],
    "noun.exc": [],
    "verb.exc": ["ran run", "gave give"],
    "adj.exc": ["happier happy"],
    "adv.exc": ["better well"],
}
# One headword per regular ending, and the inflected form that should find it.
ENDING_CASES = [
    ("noun", "dog", "dogs"),
    ("noun", "bus", "buses"),
    ("noun", "fox", "foxes"),
    ("noun", "waltz", "waltzes"),
    ("noun", "church", "churches"),
    ("noun", "dish", "dishes"),
    ("noun", "fireman", "firemen"),
    ("noun", "pony", "ponies"),
    ("verb", "jump", "jumps"),
    ("verb", "carry", "carries"),
    ("verb", "tie", "ties"),
    ("verb", "go", "goes"),
    ("verb", "love", "loved"),
    ("verb", "walk", "walked"),
    ("verb", "make", "making"),
    ("verb", "sing", "singing"),
    ("adj", "tall", "taller"),
    ("adj", "wide", "wider"),
    ("adj", "small", "smallest"),
    ("adj", "nice", "nicest"),
]
POS_LETTER = {"noun": "n", "verb": "v", "adj": "a"}
for number, (name, lemma, _) in enumerate(ENDING_CASES, start=100):
    letter = POS_LETTER[name]
    WORDNET[f"data.{name}"].append(f"{number:08} 00 {letter} 01 {lemma} 0 000 | made up")
    WORDNET[f"index.{name}"].append(f"{lemma} {letter} 1 0 1 0 {number:08}")

BRITISH_LINES = [
    "ABBEY, ˌæ b ˈiː",
    "US, ˈɐ s",
    "SCENE, s ˈiː n",
    "SEEN, s ˈiː n",
    "SAW, s ˈɔː",
    "I'LL, ˈaɪ l",
    "ILL, ˈɪ l",
]
AMERICAN_LINES = [
    "seen S IY1 N",
    "sore S AO1 R",
    "saw S AO1",
    "saw(2) S AO1",
    "water W AO1 T ER0 # a comment",
    "u.s. Y UW2 EH1 S",
    "us AH1 S",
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


@pytest.mark.parametrize(("name", "lemma", "form"), ENDING_CASES)
def test_each_regular_ending(full: Lexicon, name: str, lemma: str, form: str) -> None:
    assert lemma in {e.lemma for e in full.define(form)}


def test_a_counted_sense_comes_first_and_none_is_lost(full: Lexicon) -> None:
    # Counted 749 and 4, then the uncounted one, which the index lists first.
    assert ids(full.define("man")) == ["n-00000011", "n-00000012", "n-00000010"]


def test_the_word_count_is_hexadecimal(full: Lexicon) -> None:
    assert full.define("a")[0].synonyms == tuple("abcdefghij")


def test_a_word_ending_ss_is_not_a_plural(full: Lexicon) -> None:
    assert ids(full.define("ass")) == ["n-00000015"]


@pytest.mark.parametrize(
    "phrase", ["I'll", "I’ll", "we'll", "can't", "won't", "I'm", "they've", "it's", "he'd go"]
)
def test_contractions_have_no_entries(full: Lexicon, phrase: str) -> None:
    assert full.define(phrase) == []


def test_possessives_find_the_owner(full: Lexicon) -> None:
    assert ids(full.define("King's")) == ["n-00000019"]
    assert ids(full.define("kings’")) == ["n-00000020", "n-00000019"]
    assert ids(full.define("post office's")) == ["n-00000002"]
    assert ids(full.define("bird's-eye")) == ["n-00000021"]


def test_initials_are_not_the_word_they_spell(full: Lexicon) -> None:
    assert [p.sounds for p in full.sounds("us")] == ["ɐ s", "ɐ s"]
    assert full.sounds("U.S.") == [Pronunciation("j uː ɛ s", "American")]
    assert pronunciation_key("a.s") == "a.s"  # the plural of "a", not the word "as"
    assert full.sounds("seen.") == full.sounds("seen")


def test_british_stress_marks_are_dropped(full: Lexicon) -> None:
    assert full.sounds("abbey") == [Pronunciation("æ b iː", "British")]


def test_a_failed_build_leaves_nothing_behind(sources: Path) -> None:
    (sources / OEWN.filename).write_bytes(b"not a zip")

    with pytest.raises(zipfile.BadZipFile):
        build_lexicon(sources, sources / "broken.sqlite")

    assert not list(sources.glob("*broken.sqlite*"))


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


# The whole ARPAbet table: the sound with stress, then unstressed where it differs.
ARPABET = """AA ɑː, AE æ, AH ɐ, AO ɔː, AW aʊ, AY aɪ, B b, CH tʃ, D d, DH ð, EH ɛ, ER ɜː ɹ,
EY eɪ, F f, G g, HH h, IH ɪ, IY iː, JH dʒ, K k, L l, M m, N n, NG ŋ, OW əʊ, OY ɔɪ, P p,
R ɹ, S s, SH ʃ, T t, TH θ, UH ʊ, UW uː, V v, W w, Y j, Z z, ZH ʒ"""
UNSTRESSED = {"AH": "ə", "ER": "ə ɹ", "IY": "i"}


def test_every_arpabet_sound_with_each_stress() -> None:
    table = dict(item.split(" ", 1) for item in re.split(r",\s+", ARPABET))
    assert len(table) == 39
    for name, sound in table.items():
        for stress in ("", "1", "2"):
            assert arpabet_to_ipa([name + stress]) == sound, name + stress
        assert arpabet_to_ipa([name + "0"]) == UNSTRESSED.get(name, sound), name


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
    assert lexicon.setter_words("writer") == []
    assert lexicon.abbreviations("this writer") == []


@pytest.mark.parametrize("name", ["compiler", "this setter", "your setter", "this writer"])
def test_every_name_takes_every_ending(lexicon: Lexicon, name: str) -> None:
    for ending, words in [
        ("'s", ["MY", "MINE", "IM", "IVE"]),
        (" is", ["IM"]),
        (" has", ["IVE"]),
        ("’d", ["ID"]),
        (" would", ["ID"]),
        (" had", ["ID"]),
        ("'ll", ["ILL"]),
        (" will", ["ILL"]),
    ]:
        assert lexicon.setter_words(name + ending) == words, ending


def test_new_standard_abbreviations() -> None:
    pairs = set(read_curated_abbreviations())

    assert {("over", "O"), ("hotel", "H"), ("quietly", "P"), ("uniform", "U")} <= pairs
    assert {("x ray", "X"), ("zulu", "Z"), ("note", "G"), ("500", "D"), ("100", "C")} <= pairs
