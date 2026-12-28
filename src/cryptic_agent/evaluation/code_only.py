"""Run tier 0 (code only, no model) over many clues: the first test of any change to a check.

Each run is written whole when it finishes. It is not resumable on purpose: rows
kept from before a code change would be counted as the new code's.
"""

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cryptic_agent.agent.assemble import solve_by_code
from cryptic_agent.agent.fastpass import fast_pass
from cryptic_agent.agent.solver import SolveResult
from cryptic_agent.evaluation.run import ResultRow, hidden_urls, reveal_letters, to_row
from cryptic_agent.extraction.table_parser import ParsedClue
from cryptic_agent.jsonl import write_jsonl
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.llm.client import Usage
from cryptic_agent.tools.dictionary import Dictionary

Job = tuple[ParsedClue, list[str], str | None]  # clue, puzzles to hide, pattern


def solve_one(job: Job, dictionary: Dictionary, lexicon: Lexicon) -> ResultRow:
    clue, hidden, pattern = job
    found = fast_pass(
        clue.clue_text,
        clue.enumeration,
        dictionary,
        lexicon,
        pattern=pattern,
        exclude_urls=hidden,
    )
    solved = solve_by_code(found, dictionary, lexicon, pattern=pattern, exclude_urls=hidden)
    sheet, verdict = solved if solved else (None, None)
    result = SolveResult(
        clue.clue_text,
        clue.enumeration,
        pattern,
        [],
        sheet,
        verdict,
        Usage(),
        tier=0 if solved else None,
    )
    row = to_row(clue, result, 0.0, pattern).model_copy(update={"requests": 0})
    return row if solved else row.model_copy(update={"status": "unsolved"})


# Each worker process loads its own: a SQLite connection can't be sent to one.
_worker: tuple[Dictionary, Lexicon] | None = None


def _start_worker() -> None:
    global _worker
    _worker = Dictionary.load(), Lexicon()


def _solve_in_worker(job: Job) -> ResultRow:
    assert _worker is not None
    return solve_one(job, *_worker)


def run_code_only(
    clues: Sequence[ParsedClue],
    dictionary: Dictionary,
    lexicon: Lexicon,
    out_path: Path,
    *,
    jobs: int = 1,
    reveal_every: int | None = None,
    settings: str = "",
    on_progress: Callable[[int, int], None] | None = None,
) -> list[ResultRow]:
    hidden = hidden_urls(clues, lexicon)
    work: list[Job] = [
        (c, urls, reveal_letters(c.answer, reveal_every) if reveal_every else None)
        for c, urls in zip(clues, hidden, strict=True)
    ]

    def collect(results: Iterator[ResultRow]) -> list[ResultRow]:
        rows = []
        for row in results:
            rows.append(row.model_copy(update={"settings": settings}))
            if on_progress:
                on_progress(len(rows), len(work))
        return rows

    if jobs > 1:
        with ProcessPoolExecutor(jobs, initializer=_start_worker) as pool:
            rows = collect(pool.map(_solve_in_worker, work, chunksize=20))
    else:
        rows = collect(solve_one(job, dictionary, lexicon) for job in work)
    write_jsonl(out_path, rows)
    return rows
