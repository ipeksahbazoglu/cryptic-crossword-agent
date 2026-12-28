"""The fixed development and test sets, stored as clue keys only (sets.json).

The sets are chosen once, by seed, from full Guardian cryptics:

    test         50 clues from puzzles published on or after CUTOFF, drawn at random,
                 so its accuracy reflects the real mix of clues
    development  30 clues from puzzles before CUTOFF, spread across the parser's
                 technique hints, so rare techniques are seen too

Each puzzle gives at most one clue, and the date split means no puzzle is in both.

CUTOFF only roughly means "after the model learnt": gpt-oss-120b's stated knowledge
ends in June 2024, before every puzzle we have, and hosted models change under us.
It does leave enough recent puzzles (70) for 50 test clues from different ones.

sets.json holds no clue text: the clues are scraped and can't be published.
"""

import re
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from cryptic_agent.evaluation.run import clue_key, load_clues, sample_clues
from cryptic_agent.extraction.table_parser import ParsedClue
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.models import RawPost, normalize_phrase

SETS_FILE = Path(__file__).with_name("sets.json")
SIZES = {"dev": 30, "test": 50}
SEED = 42
CUTOFF = date(2026, 10, 1)
# The newest puzzle when the sets were made. Later scrapes add posts, which would
# change the draw, so regeneration ignores them.
UNTIL = date(2026, 12, 19)

# A clue number used in a clue ("see 9", "18ac", "for 8"): up to two digits that are not
# a percentage, a price, an ordinal or part of a longer number. This also drops a few
# clues where a small number is only a number, which costs a set nothing.
_REFERENCE = re.compile(
    r"(?<![\w.,£$€])[1-9]\d?(?:\s*(?:across|down|ac|dn|a|d))?(?!\w|[.,]\d|\s*%)", re.I
)


class EvalSets(BaseModel):
    model_config = ConfigDict(frozen=True)

    seed: int
    cutoff: date
    until: date
    dev: list[str]  # clue keys: source_url#number-direction
    test: list[str]


class MissingCluesError(RuntimeError):
    """The scraped data lacks clues that a set names."""


def needs_another_clue(clue_text: str) -> bool:
    return bool(_REFERENCE.search(clue_text))


def build_sets(
    posts: Sequence[RawPost], *, seed: int = SEED, cutoff: date = CUTOFF, until: date = UNTIL
) -> EvalSets:
    posts = [p for p in posts if p.date.date() <= until]

    def usable(since: date | None, before: date | None) -> list[ParsedClue]:
        kept = [p for p in posts if before is None or p.date.date() < before]
        clues = load_clues(kept, since=since, full_cryptics_only=True)
        return [c for c in clues if not needs_another_clue(c.clue_text)]

    dev = sample_clues(usable(None, cutoff), SIZES["dev"], seed, one_per_puzzle=True)
    test = sample_clues(
        usable(cutoff, None), SIZES["test"], seed, one_per_puzzle=True, stratify=False
    )
    if len(dev) < SIZES["dev"] or len(test) < SIZES["test"]:
        raise MissingCluesError(
            f"only {len(dev)} development and {len(test)} test clues: not enough puzzles"
        )
    return EvalSets(
        seed=seed,
        cutoff=cutoff,
        until=until,
        dev=sorted(map(clue_key, dev)),
        test=sorted(map(clue_key, test)),
    )


def load_sets(path: Path = SETS_FILE) -> EvalSets:
    return EvalSets.model_validate_json(path.read_text(encoding="utf-8"))


def set_clues(posts: Sequence[RawPost], keys: Sequence[str]) -> list[ParsedClue]:
    """The named clues, in the order given."""
    by_key = {clue_key(c): c for c in load_clues(posts)}
    missing = [k for k in keys if k not in by_key]
    if missing:
        raise MissingCluesError(
            f"{len(missing)} of {len(keys)} clues are not in the scraped data "
            f"(first: {missing[0]}); run cryptic-agent scrape"
        )
    return [by_key[k] for k in keys]


def held_out_urls(posts: Sequence[RawPost], lexicon: Lexicon, keys: Sequence[str]) -> set[str]:
    """Every puzzle that learning must leave out: each set clue's own, and any other
    that printed the same clue, in the past-clue data or in the scraped posts.

    Compare with lexicon.store.url_variants: sources spell the same URL differently.
    """
    clues = set_clues(posts, keys)
    urls = {c.source_url for c in clues}
    for reprints in lexicon.clue_urls([c.clue_text for c in clues]).values():
        urls |= reprints
    texts = {normalize_phrase(c.clue_text) for c in clues}
    urls |= {c.source_url for c in load_clues(posts) if normalize_phrase(c.clue_text) in texts}
    return urls
