"""Score the solver on real clues, reproducibly and fairly.

    sample  a seeded, stratified sample of scraped clues (blogger's answer known)
    run     solve each one, appending a ResultRow to a JSONL file as it goes, so an
            interrupted run resumes where it stopped (the free tier makes a
            100-clue run take about an hour)
    report  accuracy and fully backed share, overall and by clue type, and requests

The fixed development and test sets are in sets.py, the model-only run in alone.py,
the no-model run in code_only.py, and run-against-run in compare.py.

Fairness: each clue's own puzzle, and any other puzzle that printed the same clue,
is hidden from every lexicon lookup (`exclude_urls`), so the solver can never look up
the clue it is being tested on.
"""

import json
import logging
import random
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from cryptic_agent.agent.solver import SolveResult
from cryptic_agent.agent.tools import Toolbox
from cryptic_agent.extraction.table_parser import ParsedClue, parse_clues
from cryptic_agent.jsonl import append_jsonl, read_jsonl
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.llm.client import (
    Completion,
    Effort,
    InvalidToolCallError,
    LLMClient,
    LLMError,
    Message,
    RateLimitedError,
    RequestTooLargeError,
    StructuredOutputError,
)
from cryptic_agent.models import RawPost, normalize_phrase

logger = logging.getLogger(__name__)

# Technique names for the clues in the fixed sets, labelled by hand from the bloggers'
# explanations: the parser's hints leave most of them "unmarked".
LABELS_FILE = Path(__file__).with_name("labels.json")


def load_labels() -> dict[str, list[str]]:
    labels: dict[str, list[str]] = json.loads(LABELS_FILE.read_text(encoding="utf-8"))
    return labels


class ProviderFailedError(RuntimeError):
    """The provider failed (network, key, server), which says nothing about the clue.

    Not an LLMError, so the solver can't catch it and hand back a result to be saved.
    """


@dataclass
class StopOnProviderFailure:
    """An LLMClient for evaluation runs. The model's own bad replies and quota errors
    reach the solver as usual; anything else stops the run."""

    llm: LLMClient

    def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        json_schema: Mapping[str, Any] | None = None,
        max_tokens: int = 4096,
        effort: Effort | None = None,
    ) -> Completion:
        try:
            return self.llm.complete(
                messages,
                tools=tools,
                json_schema=json_schema,
                max_tokens=max_tokens,
                effort=effort,
            )
        except (
            RateLimitedError,
            RequestTooLargeError,
            StructuredOutputError,
            InvalidToolCallError,
        ):
            raise
        except LLMError as exc:
            raise ProviderFailedError(str(exc)) from exc


class SolvesClues(Protocol):
    def solve(self, clue: str, enumeration: str, *, pattern: str | None = None) -> SolveResult: ...


class ResultRow(BaseModel):
    """One evaluated clue."""

    model_config = ConfigDict(frozen=True)

    key: str  # source_url#number-direction: identifies the clue across runs
    clue: str
    enumeration: str
    kind: str  # the blogger's wordplay type hint, or "unmarked"
    expected: str
    answer: str | None
    status: str  # confirmed | pencilled | unsure | unsolved (code only) | error
    right: bool
    tokens: int
    tool_calls: int
    seconds: float
    pattern: str | None = None
    error: str = ""
    tier: int | None = None  # 0 code only, 1 one model call, 2 the agent
    models: list[str] = []  # every model that replied: more than one spoils a comparison
    requests: int | None = None  # model calls, refused ones too; None in older runs
    settings: str = ""  # mode and whatever else changes how it solves; "" in older runs


def clue_key(clue: ParsedClue) -> str:
    return f"{clue.source_url}#{clue.number}-{clue.direction or '?'}"


def kind_of(clue: ParsedClue) -> str:
    return clue.type_hints[0] if len(clue.type_hints) == 1 else "unmarked"


# Easier puzzle series, kept out of evaluations of full cryptics.
EASY_SERIES = ("quiptic", "quick cryptic")


def load_clues(
    posts: Iterable[RawPost], *, since: date | None = None, full_cryptics_only: bool = False
) -> list[ParsedClue]:
    """Every parsed clue, de-duplicated by key (a few posts repeat a clue).

    since: only puzzles published on or after this date.
    full_cryptics_only: leave out the easier series (Quiptic, Quick Cryptic).
    """
    clues: dict[str, ParsedClue] = {}
    for post in posts:
        if since and post.date.date() < since:
            continue
        if full_cryptics_only and any(s in post.title.lower() for s in EASY_SERIES):
            continue
        for clue in parse_clues(post):
            clues.setdefault(clue_key(clue), clue)
    return list(clues.values())


def sample_clues(
    clues: Sequence[ParsedClue],
    n: int,
    seed: int,
    *,
    stratify: bool = True,
    one_per_puzzle: bool = False,
) -> list[ParsedClue]:
    """A reproducible sample spread evenly across clue kinds (round-robin by kind).

    Stratifying keeps rare kinds (reversals, homophones) from being drowned out
    by anagrams, so per-kind accuracy means something. Without it the sample is
    plain random, so overall accuracy reflects the real mix.
    """
    rng = random.Random(seed)
    groups: defaultdict[str, list[ParsedClue]] = defaultdict(list)
    for clue in sorted(clues, key=clue_key):  # sorted: same input order every time
        groups[kind_of(clue) if stratify else ""].append(clue)
    for group in groups.values():
        rng.shuffle(group)
    kinds = sorted(groups)
    picked: list[ParsedClue] = []
    used: set[str] = set()  # puzzles already drawn from
    while len(picked) < n and any(groups.values()):
        for kind in kinds:
            group = groups[kind]
            while one_per_puzzle and group and group[-1].source_url in used:
                group.pop()
            if group and len(picked) < n:
                picked.append(group.pop())
                used.add(picked[-1].source_url)
    return picked


def reveal_letters(answer: str, every: int) -> str:
    """Simulated crossing letters: show every `every`-th letter, 'MERINGUES' -> 'M?R?N?U?S'."""
    return "".join(ch if i % every == 0 else "?" for i, ch in enumerate(answer))


def to_row(clue: ParsedClue, result: SolveResult, seconds: float, pattern: str | None) -> ResultRow:
    status = result.verdict.status if result.verdict else "error"
    return ResultRow(
        key=clue_key(clue),
        clue=clue.clue_text,
        enumeration=clue.enumeration,
        kind=kind_of(clue),
        expected=clue.answer,
        answer=result.answer,
        status=status,
        right=result.answer == clue.answer,
        tokens=result.usage.total_tokens,
        tool_calls=sum(1 for s in result.steps if s.kind == "tool"),
        seconds=round(seconds, 1),
        pattern=pattern,
        error=result.error[:300],
        tier=result.tier,
        models=sorted({s.model for s in result.steps if s.model}),
        requests=sum(1 for s in result.steps if s.kind == "call"),
    )


def hidden_urls(clues: Sequence[ParsedClue], lexicon: Lexicon) -> list[list[str]]:
    """For each clue, the puzzles to hide while it is solved (see Fairness, above)."""
    reprints = lexicon.clue_urls([c.clue_text for c in clues]) if clues else {}
    return [sorted({c.source_url} | reprints[normalize_phrase(c.clue_text)]) for c in clues]


def models_used(rows: Iterable[ResultRow]) -> list[str]:
    return sorted({model for row in rows for model in row.models})


def run_evaluation(
    clues: Sequence[ParsedClue],
    make_solver: Callable[[Toolbox], SolvesClues],
    base_toolbox: Toolbox,
    out_path: Path,
    *,
    reveal_every: int | None = None,
    on_row: Callable[[ResultRow, int, int], None] | None = None,
    settings: str = "",
) -> list[ResultRow]:
    """Solve each clue not already in `out_path`, appending results as they come."""
    done = {r.key for r in read_jsonl(out_path, ResultRow)} if out_path.exists() else set()
    todo = [c for c in clues if clue_key(c) not in done]
    logger.info("%d clues: %d already done, %d to solve", len(clues), len(done), len(todo))

    hidden = hidden_urls(todo, base_toolbox.lexicon)
    for i, (clue, urls) in enumerate(zip(todo, hidden, strict=True), start=1):
        toolbox = Toolbox(base_toolbox.dictionary, base_toolbox.lexicon, exclude_urls=urls)
        pattern = reveal_letters(clue.answer, reveal_every) if reveal_every else None
        started = time.monotonic()
        try:
            result = make_solver(toolbox).solve(clue.clue_text, clue.enumeration, pattern=pattern)
        except RateLimitedError as exc:
            # Nothing is written for this clue, so re-running resumes right here.
            logger.warning("stopping after %d/%d clues: out of quota (%s)", i - 1, len(todo), exc)
            raise
        row = to_row(clue, result, time.monotonic() - started, pattern)
        row = row.model_copy(update={"settings": settings})
        append_jsonl(out_path, [row])
        if on_row:
            on_row(row, i, len(todo))
    return [r for r in read_jsonl(out_path, ResultRow) if r.key in {clue_key(c) for c in clues}]


@dataclass(frozen=True)
class Summary:
    total: int
    right: int
    by_status: dict[str, tuple[int, int]]  # status -> (right, total)
    by_kind: dict[str, tuple[int, int]]
    confirmed_wrong: list[ResultRow]
    tokens: int
    by_tier: dict[str, tuple[int, int, int]]  # tier -> (right, total, tokens)
    backed_by_kind: dict[str, int]  # answers with every part backed
    requests: tuple[int, int]  # (model calls, clues that recorded them)
    by_technique: dict[str, tuple[int, int, int]]  # hand label -> (right, backed, total)


def summarise(
    rows: Sequence[ResultRow], labels: Mapping[str, Sequence[str]] | None = None
) -> Summary:
    def tally(key: Callable[[ResultRow], str]) -> dict[str, tuple[int, int]]:
        counts: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
        for row in rows:
            counts[key(row)][0] += row.right
            counts[key(row)][1] += 1
        return {k: (v[0], v[1]) for k, v in sorted(counts.items())}

    counted = [r.requests for r in rows if r.requests is not None]
    labelled: defaultdict[str, list[ResultRow]] = defaultdict(list)
    for row in rows:
        for technique in (labels or {}).get(row.key, ()):
            labelled[technique].append(row)
    return Summary(
        by_technique={
            technique: (
                sum(r.right for r in group),
                sum(r.status == "confirmed" for r in group),
                len(group),
            )
            for technique, group in sorted(labelled.items())
        },
        backed_by_kind={
            kind: sum(r.kind == kind and r.status == "confirmed" for r in rows)
            for kind in sorted({r.kind for r in rows})
        },
        requests=(sum(counted), len(counted)),
        total=len(rows),
        right=sum(r.right for r in rows),
        by_status=tally(lambda r: r.status),
        by_kind=tally(lambda r: r.kind),
        confirmed_wrong=[r for r in rows if r.status == "confirmed" and not r.right],
        tokens=sum(r.tokens for r in rows),
        by_tier={
            label: (
                sum(r.right for r in group),
                len(group),
                sum(r.tokens for r in group),
            )
            for label, group in _group_by_tier(rows).items()
        },
    )


def _group_by_tier(rows: Sequence[ResultRow]) -> dict[str, list[ResultRow]]:
    labels = {0: "tier 0 (code)", 1: "tier 1 (one call)", 2: "tier 2 (agent)", None: "no tier"}
    groups: dict[str, list[ResultRow]] = {}
    for row in sorted(rows, key=lambda r: -1 if r.tier is None else r.tier):
        groups.setdefault(labels.get(row.tier, f"tier {row.tier}"), []).append(row)
    return groups


def format_report(summary: Summary) -> str:
    def pct(right: int, total: int) -> str:
        return f"{right:>3}/{total:<3} {right / total:6.1%}" if total else "  -"

    backed = sum(summary.backed_by_kind.values())
    lines = [
        f"Overall       {pct(summary.right, summary.total)} right",
        f"Fully backed  {pct(backed, summary.total)}",
        "",
        "By verdict:",
    ]
    for status in ("confirmed", "pencilled", "unsure", "unsolved", "error"):
        if status in summary.by_status:
            lines.append(f"  {status:<10} {pct(*summary.by_status[status])}")
    lines += ["", "By clue type (blogger's label), right | fully backed:"]
    lines += [
        f"  {kind:<20} {pct(right, total)}  | {pct(summary.backed_by_kind[kind], total)}"
        for kind, (right, total) in summary.by_kind.items()
    ]
    if summary.by_technique:
        lines += ["", "By technique (hand labels; a clue can count in several), right | backed:"]
        lines += [
            f"  {technique:<20} {pct(right, total)}  | {pct(backed, total)}"
            for technique, (right, backed, total) in summary.by_technique.items()
        ]
    lines += [
        "",
        f"CONFIRMED BUT WRONG: {len(summary.confirmed_wrong)}",
        *[
            f"  {r.clue} ({r.enumeration}): said {r.answer}, expected {r.expected}"
            for r in summary.confirmed_wrong
        ],
        "",
        f"Tokens: {summary.tokens:,} ({summary.tokens // max(summary.total, 1):,} per clue)",
    ]
    calls, clues = summary.requests
    if clues:
        lines.append(f"Requests: {calls:,} ({calls / clues:.1f} per clue)")
    if any(label != "no tier" for label in summary.by_tier):
        lines += ["", "By tier (answered there; tokens include every tier tried):"]
        for label, (right, total, tokens) in summary.by_tier.items():
            lines.append(
                f"  {label:<18} {pct(right, total)}  {tokens // max(total, 1):>6,} tokens/clue"
            )
    return "\n".join(lines)


def load_posts(path: Path) -> list[RawPost]:
    return read_jsonl(path, RawPost)
