"""Read the dictionary (Open English WordNet) and the pronunciation dictionaries.

Pronunciations from both sources are written in one notation, so they can be compared:
Britfone's IPA without stress marks, one space between sounds ("scene" -> "s iː n").
American entries keep their r's ("saw" and "sore" differ there, not in British English).
"""

import re
import zipfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from cryptic_agent.models import strip_accents

BRITISH = "British"
AMERICAN = "American"

_WORDNET_DIR = "english_wordnet/"
# WordNet's file name -> the letter we store for that part of speech.
WORDNET_POS = {"noun": "n", "verb": "v", "adj": "a", "adv": "r"}
# The number for it inside a sense key; 5 is a "satellite" adjective.
_KEY_POS = {"1": "n", "2": "v", "3": "a", "4": "r", "5": "a"}

# CMUdict's ARPAbet -> the same IPA symbols Britfone uses.
_ARPABET = {
    "AA": "ɑː", "AE": "æ", "AH": "ɐ", "AO": "ɔː", "AW": "aʊ", "AY": "aɪ", "B": "b", "CH": "tʃ",
    "D": "d", "DH": "ð", "EH": "ɛ", "ER": "ɜː ɹ", "EY": "eɪ", "F": "f", "G": "g", "HH": "h",
    "IH": "ɪ", "IY": "iː", "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ",
    "OW": "əʊ", "OY": "ɔɪ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ",
    "UH": "ʊ", "UW": "uː", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}  # fmt: skip
# Vowels British English writes differently when unstressed (ARPAbet stress digit 0).
_UNSTRESSED = {"AH": "ə", "ER": "ə ɹ", "IY": "i"}


def pronunciation_key(word: str) -> str:
    """How a word is filed for sounds. Unlike normalize_phrase it keeps apostrophes and
    the dots of initials: "I'll" is not said like "ill", nor "U.S." like "us".
    """
    text = strip_accents(word).lower().replace("’", "'")
    words = []
    for token in re.findall(r"[a-z0-9'.]+", text):
        # Kept whole: "u.s." is the country and CMUdict's "a.s" the plural of the letter A.
        if re.fullmatch(r"(?:[a-z]\.)+[a-z]\.?", token):
            words.append(token)
        elif plain := token.replace(".", ""):
            words.append(plain)
    return " ".join(words)


def arpabet_to_ipa(phones: list[str]) -> str:
    """['S', 'IY1', 'N'] -> 's iː n'."""
    sounds = []
    for phone in phones:
        name = phone.rstrip("012")
        unstressed = phone.endswith("0") and name in _UNSTRESSED
        sounds.append(_UNSTRESSED[name] if unstressed else _ARPABET[name])
    return " ".join(sounds)


def read_britfone(path: Path) -> Iterator[tuple[str, str]]:
    """(word, sounds) per line of 'WORD(2), s ˈiː n'; '_' stands for a space."""
    for line in path.read_text(encoding="utf-8").splitlines():
        word, _, phones = line.partition(",")
        word = re.sub(r"\(\d+\)$", "", word.strip()).replace("_", " ")
        if word and phones.strip():
            yield pronunciation_key(word), " ".join(re.sub("[ˈˌ]", "", phones).split())


def read_cmudict(path: Path) -> Iterator[tuple[str, str]]:
    """(word, sounds) per line of 'seen(2) S IY1 N # comment'."""
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("#")[0].split()
        if len(parts) > 1:
            word = re.sub(r"\(\d+\)$", "", parts[0])
            yield pronunciation_key(word), arpabet_to_ipa(parts[1:])


def _lines(archive: zipfile.ZipFile, name: str) -> Iterator[str]:
    for line in archive.read(_WORDNET_DIR + name).decode("utf-8").splitlines():
        if line and not line.startswith("  "):  # the licence header is indented
            yield line


def read_wordnet_entries(path: Path) -> Iterator[tuple[str, str, str, list[str]]]:
    """(id, pos, gloss, synonyms) for every entry (WordNet calls them synsets).

    A data line is 'offset file type count word lex_id ... pointers | gloss', the count
    in hex. The id is the pos and offset, fixed because the source file is pinned.
    """
    with zipfile.ZipFile(path) as archive:
        for name, pos in WORDNET_POS.items():
            for line in _lines(archive, f"data.{name}"):
                head, _, gloss = line.partition(" | ")
                fields = head.split()
                words = fields[4 : 4 + 2 * int(fields[3], 16) : 2]
                # Adjectives may carry a position marker: "galore(ip)".
                synonyms = [re.sub(r"\((a|p|ip)\)$", "", w).replace("_", " ") for w in words]
                yield f"{pos}-{fields[0]}", pos, gloss.rstrip(), synonyms


def _sense_counts(archive: zipfile.ZipFile) -> Counter[tuple[str, str]]:
    """How often each (lemma, entry id) was met in WordNet's hand-tagged texts.

    cntlist.rev counts by sense key ('man%1:18:00::', 1 meaning noun); index.sense says
    which entry a key belongs to. Many senses have no count.
    """
    entry_of = {}
    for line in _lines(archive, "index.sense"):
        key, offset, *_ = line.split()
        lemma, _, rest = key.partition("%")
        entry_of[key] = lemma.replace("_", " "), f"{_KEY_POS[rest[0]]}-{offset}"
    counts: Counter[tuple[str, str]] = Counter()
    for line in _lines(archive, "cntlist.rev"):
        key, _, count = line.split()
        if key in entry_of:
            counts[entry_of[key]] += int(count)
    return counts


def read_wordnet_senses(path: Path) -> Iterator[tuple[str, str, int, str]]:
    """(lemma, pos, rank, entry id). Rank 0 is the sense counted most often; senses with
    equal or no counts stay in the dictionary's own order.
    """
    with zipfile.ZipFile(path) as archive:
        counts = _sense_counts(archive)
        for name, pos in WORDNET_POS.items():
            for line in _lines(archive, f"index.{name}"):
                fields = line.split()
                lemma = fields[0].replace("_", " ")
                offsets = fields[-int(fields[2]) :]  # as many as the third field says
                ids = [f"{pos}-{offset}" for offset in offsets]
                ids.sort(key=lambda id_: -counts[lemma, id_])
                for rank, id_ in enumerate(ids):
                    yield lemma, pos, rank, id_


def read_wordnet_exceptions(path: Path) -> Iterator[tuple[str, str, str]]:
    """(form, pos, lemma) for irregular inflections: 'ran' is the verb 'run'."""
    with zipfile.ZipFile(path) as archive:
        for name, pos in WORDNET_POS.items():
            for line in _lines(archive, f"{name}.exc"):
                form, *lemmas = line.split()
                for lemma in lemmas:
                    yield form.replace("_", " "), pos, lemma.replace("_", " ")
