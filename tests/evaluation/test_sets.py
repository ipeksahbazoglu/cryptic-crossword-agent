import re
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path

import pytest

from cryptic_agent import config
from cryptic_agent.evaluation.run import clue_key, load_posts
from cryptic_agent.evaluation.sets import (
    SIZES,
    MissingCluesError,
    build_sets,
    held_out_urls,
    load_sets,
    needs_another_clue,
    set_clues,
)
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.models import RawPost
from cryptic_agent.scraper.scrape import output_path

KEY = re.compile(r"https://fifteensquared\.net/\S+#\d+-(across|down|\?)")


def puzzle(key: str) -> str:
    return key.rsplit("#", 1)[0]


def test_committed_sets_have_the_right_sizes_and_no_duplicates() -> None:
    sets = load_sets()

    assert (len(sets.dev), len(sets.test)) == (SIZES["dev"], SIZES["test"]) == (30, 50)
    assert len(set(sets.dev + sets.test)) == 80
    assert all(KEY.fullmatch(key) for key in sets.dev + sets.test)  # keys, never clue text


def test_no_puzzle_is_in_both_committed_sets() -> None:
    sets = load_sets()

    assert not {puzzle(k) for k in sets.dev} & {puzzle(k) for k in sets.test}


def post(number: int, day: date, clue: str = "Senator arranged crime") -> RawPost:
    """A post with two clues, the second of them invented to be one of a kind."""
    rows = "".join(
        f"| {n} | {text} (7) | Answer TREASON |\n"
        for n, text in ((1, clue), (2, f"Senator arranged by gang {'z' * number}"))
    )
    return RawPost(
        id=number,
        date=datetime(day.year, day.month, day.day),
        url=f"https://fifteensquared.net/{number}/",
        title=f"Guardian {number}",
        content_markdown="| | | |\n| --- | --- | --- |\n" + rows,
    )


OLD = [post(i, date(2026, 1, 1)) for i in range(1, 41)]
NEW = [post(i, date(2026, 11, 1)) for i in range(41, 101)]


def test_sets_take_one_clue_per_puzzle_and_split_by_date() -> None:
    sets = build_sets(OLD + NEW)

    dev, test = ({puzzle(k) for k in keys} for keys in (sets.dev, sets.test))
    assert (len(dev), len(test)) == (30, 50)
    assert dev <= {p.url for p in OLD}
    assert test <= {p.url for p in NEW}
    assert sets == build_sets(list(reversed(OLD + NEW)))  # same data, same sets


def test_later_scrapes_do_not_change_the_sets() -> None:
    later = [post(i, date(2027, 3, 1)) for i in range(101, 121)]

    assert build_sets(OLD + NEW + later) == build_sets(OLD + NEW)


def test_too_few_puzzles_is_an_error() -> None:
    with pytest.raises(MissingCluesError, match="not enough"):
        build_sets(OLD + NEW[:10])


@pytest.mark.parametrize(
    "clue",
    ["See 9", "Dog for 18ac", "6 across failing", "Like café when smothered by 22", "21d’s kid"],
)
def test_clues_that_need_another_answer(clue: str) -> None:
    assert needs_another_clue(clue)


@pytest.mark.parametrize(
    "clue",
    ["Rug at 50% off", "Apple £1,000 from the past", "Ejected on the 4th", "200 enter, wasted"],
)
def test_numbers_that_are_only_numbers(clue: str) -> None:
    assert not needs_another_clue(clue)


def test_set_clues_keeps_order_and_reports_missing_clues() -> None:
    keys = ["https://fifteensquared.net/2/#1-?", "https://fifteensquared.net/1/#2-?"]

    assert [clue_key(c) for c in set_clues(OLD, keys)] == keys
    with pytest.raises(MissingCluesError, match="1 of 1"):
        set_clues(OLD, ["https://fifteensquared.net/999/#1-?"])


def test_held_out_urls_include_every_reprint(lexicon: Lexicon) -> None:
    posts = [
        post(1, date(2026, 11, 1), "Love god's sparkling rose"),  # also in the lexicon
        post(2, date(2026, 11, 2), "Love god’s sparkling rose!"),  # also scraped again
        post(3, date(2026, 11, 3)),
    ]

    urls = held_out_urls(posts, lexicon, ["https://fifteensquared.net/1/#1-?"])

    assert urls == {
        "https://fifteensquared.net/1/",
        "https://fifteensquared.net/2/",
        "https://fifteensquared.net/guardian-1/",
    }


@pytest.fixture(scope="module")
def real_posts() -> Iterator[list[RawPost]]:
    path: Path = output_path(config.raw_dir(), "guardian")
    if not path.exists():
        pytest.skip("no scraped Guardian clues; run: uv run cryptic-agent scrape")
    yield load_posts(path)


def test_committed_sets_match_the_scraped_clues(real_posts: list[RawPost]) -> None:
    sets = load_sets()

    dates = {p.url: p.date.date() for p in real_posts}
    dev, test = set_clues(real_posts, sets.dev), set_clues(real_posts, sets.test)
    assert all(dates[c.source_url] < sets.cutoff for c in dev)
    assert all(sets.cutoff <= dates[c.source_url] <= sets.until for c in test)
    assert not any(needs_another_clue(c.clue_text) for c in dev + test)


def test_sets_leave_out_clues_that_need_another_answer() -> None:
    # Every puzzle has one such clue and one ordinary one.
    posts = [post(p.id, p.date.date(), "Senator arranged, see 9") for p in OLD + NEW]

    sets = build_sets(posts)

    assert all(key.endswith("#2-?") for key in sets.dev + sets.test)
