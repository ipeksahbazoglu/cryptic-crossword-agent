"""Command-line entry point: `cryptic-agent <command> [options]`.

Each pipeline stage is a subcommand. Handlers take the parsed arguments and
return a process exit code; stage logic lives in its own module, not here.
"""

import argparse
import asyncio
import logging
import os
import re
import sys
import textwrap
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

import requests
import uvicorn
from dotenv import find_dotenv, load_dotenv

from cryptic_agent import config
from cryptic_agent.agent.ledger import format_ledger
from cryptic_agent.agent.solver import Solver, Step
from cryptic_agent.agent.tools import Toolbox
from cryptic_agent.evaluation.alone import ModelAlone
from cryptic_agent.evaluation.code_only import run_code_only
from cryptic_agent.evaluation.compare import compare, format_comparison
from cryptic_agent.evaluation.run import (
    ProviderFailedError,
    ResultRow,
    SolvesClues,
    StopOnProviderFailure,
    clue_key,
    format_report,
    load_clues,
    load_labels,
    load_posts,
    models_used,
    run_evaluation,
    sample_clues,
    summarise,
)
from cryptic_agent.evaluation.sets import (
    CUTOFF,
    SEED,
    SETS_FILE,
    UNTIL,
    MissingCluesError,
    build_sets,
    held_out_urls,
    load_sets,
    set_clues,
)
from cryptic_agent.extraction.table_parser import ParsedClue
from cryptic_agent.jsonl import JsonlError, drop_partial_line, read_jsonl
from cryptic_agent.lexicon.build import build_lexicon
from cryptic_agent.lexicon.sources import CRYPTICS, MOBY, SOURCES, ChecksumMismatchError, fetch
from cryptic_agent.lexicon.store import Lexicon, LexiconNotFoundError
from cryptic_agent.lexicon.store import default_path as lexicon_path
from cryptic_agent.llm.client import RateLimitedError
from cryptic_agent.llm.gateway import make_gateway
from cryptic_agent.mcp_server import serve
from cryptic_agent.scraper.client import MAX_PER_PAGE, CategoryNotFoundError, WordPressClient
from cryptic_agent.scraper.scrape import output_path, scrape_category
from cryptic_agent.tools.dictionary import Dictionary, DictionaryNotFoundError
from cryptic_agent.tutor.chat import Tutor
from cryptic_agent.tutor.store import Store, StoreError, connect_store
from cryptic_agent.tutor.web import create_app

Handler = Callable[[argparse.Namespace], int]

SAMPLE_SIZE = 50  # clues in an eval run that samples, unless --n says otherwise
SET_CATEGORY = "guardian"  # where the development and test sets come from


def _scrape(args: argparse.Namespace) -> int:
    out_path = args.output or output_path(config.raw_dir(), args.category)
    try:
        summary = scrape_category(
            WordPressClient(), args.category, max_pages=args.pages, out_path=out_path
        )
    except (CategoryNotFoundError, requests.RequestException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"Fetched {summary.fetched} posts ({summary.new} new). "
        f"{summary.total} posts in {summary.path}"
    )
    return 0


def _ingest(args: argparse.Namespace) -> int:
    sources_dir = config.lexicon_dir() / "sources"
    for name in args.source or list(SOURCES):
        source = SOURCES[name]
        try:
            path = fetch(source, sources_dir)
        except ChecksumMismatchError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"{source.name}: {path}\n  licence: {source.licence}")

    if all((sources_dir / s.filename).exists() for s in (MOBY, CRYPTICS)):
        print("building the lexicon (about a minute)...")
        summary = build_lexicon(sources_dir, lexicon_path())
        print(f"lexicon: {summary.path}")
        for table, count in summary.counts.items():
            print(f"  {table:16s} {count:>10,}")
    else:
        print(
            "lexicon not built: needs the moby and cryptics sources (run ingest without --source)"
        )
    return 0


def _print_step(step: Step) -> None:
    if step.kind == "fastpass":
        print(textwrap.indent(step.text, "  "))
    elif step.kind == "tier":
        print(f"-- {step.text}")
    elif step.kind == "thought":
        print(f"  thinking: {textwrap.shorten(step.text, 300)}")
    elif step.kind == "tool":
        args = ", ".join(f"{k}={v!r}" for k, v in step.arguments.items())
        print(f"  tool: {step.tool}({args})\n        -> {textwrap.shorten(step.result, 200)}")


def _solve(args: argparse.Namespace) -> int:
    try:
        toolbox = Toolbox(Dictionary.load(), Lexicon())
    except (LexiconNotFoundError, DictionaryNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    llm = make_gateway()
    solver = Solver(
        llm,
        toolbox,
        on_step=None if args.quiet else _print_step,
        fast_pass=not args.no_fast_pass,
        strategy=args.strategy,
    )
    print(f"Clue: {args.clue} ({args.enumeration})")
    result = solver.solve(args.clue, args.enumeration, pattern=args.pattern)

    if result.verdict is None or result.worksheet is None:
        print(f"\nNo valid worksheet: {result.error}", file=sys.stderr)
        return 1
    if result.error:  # the agent failed, but tier 1 left a worksheet
        print(f"\nThe agent failed, so this is the first attempt: {result.error}", file=sys.stderr)
    verdict, worksheet = result.verdict, result.worksheet
    tier = {0: "code only", 1: "one model call", 2: "the agent"}.get(result.tier or 0, "")
    print(f"\nANSWER: {verdict.answer}  [{verdict.status.upper()}]  (tier {result.tier}: {tier})")
    for d in worksheet.definitions:
        print(f"  definition: {d.text!r} ({d.position})")
    for w in worksheet.wordplay:
        indicator = f", indicator {w.indicator!r}" if w.indicator else ""
        print(f"  wordplay:   {w.mechanism} of {w.fodder!r}{indicator} -> {w.produces}")
        print(f"              {w.explanation}")
    if worksheet.link_words:
        print(f"  link words: {', '.join(repr(w) for w in worksheet.link_words)}")
    if worksheet.alternatives:
        print(f"  alternatives: {', '.join(worksheet.alternatives)}")
    print("checks:")
    for c in verdict.checks:
        mark = {True: "ok", False: "FAIL", None: "?"}[c.passed]
        print(f"  [{mark:>4}] {c.name}: {c.detail}")
    if args.tokens:
        print("\ntokens, call by call:")
        print(textwrap.indent(format_ledger(result), "  "))
    print(
        f"cost: {llm.totals.requests} requests, {result.usage.total_tokens:,} tokens, "
        f"waited {llm.totals.waited_seconds:.0f}s for rate limits"
    )
    return 0


def _pinned_model() -> str:
    """The one model an eval run uses: the first configured one whose key is set."""
    chosen = config.models()
    with_key = [(p, m) for p, m in chosen if os.environ.get(config.KEY_ENV_VARS[p])]
    return ":".join((with_key or chosen)[0])


def _mode(args: argparse.Namespace) -> str:
    if args.code_only:
        return "code-only"
    return "alone" if args.model_alone else str(args.strategy)


def _settings(args: argparse.Namespace) -> str:
    """What changes how clues are solved, stored with each row of a run."""
    parts = [_mode(args)]
    if args.reveal_every:
        parts.append(f"reveal every {args.reveal_every}")
    if args.no_fast_pass and _mode(args) in ("tiered", "agent"):
        parts.append("no fast pass")
    return ", ".join(parts)


def _other_settings(args: argparse.Namespace, rows: Sequence[ResultRow]) -> str:
    """How the file's rows were made, if not as asked for now; "" if they match."""
    wanted = _settings(args)
    for row in rows:
        if row.settings and row.settings != wanted:
            return row.settings
        # Runs from before settings were stored all used the solver with a model.
        if not row.settings and _mode(args) in ("alone", "code-only"):
            return "tiered or agent, unrecorded"
    return ""


def _run_name(args: argparse.Namespace) -> str:
    """The results file name for an eval run.

    Every flag that changes how clues are solved must be in the name, or a second
    run finds the first run's rows and reports them as its own.
    """
    if args.name:
        return str(args.name)
    reveal = f"-reveal{args.reveal_every}" if args.reveal_every else ""
    if args.code_only:
        scope = args.set or args.category.replace("/", "_") + (
            f"-n{args.n}-seed{args.seed}" if args.n else "-all"
        )
        since = f"-since{args.since}" if args.since and not args.set else ""
        with_test = "-with-test" if args.include_test else ""
        return f"code-only-{scope}{since}{reveal}{with_test}"
    mode = _mode(args)
    # A set's results are kept for months, so say which model even by default.
    chosen = _pinned_model() if args.set or os.environ.get(config.MODELS_ENV_VAR) else ""
    if args.set:
        start = args.set
    else:
        start = f"{args.category.replace('/', '_')}-n{args.n or SAMPLE_SIZE}-seed{args.seed}"
    return (
        f"{start}-{mode}{reveal}"
        + ("-nofastpass" if args.no_fast_pass and not args.model_alone else "")
        + (f"-{re.sub(r'[^A-Za-z0-9.]+', '_', chosen)}" if chosen else "")
    )


def _eval_clues(args: argparse.Namespace) -> list[ParsedClue]:
    if args.code_only and args.set == "test" and not args.include_test:
        raise MissingCluesError("the test set is for scoring, not tuning: add --include-test")
    category = SET_CATEGORY if args.set else args.category
    posts_path = output_path(config.raw_dir(), category)
    if not posts_path.exists():
        raise MissingCluesError(f"no scraped clues at {posts_path}; run cryptic-agent scrape")
    posts = load_posts(posts_path)
    if args.set:
        sets = load_sets()
        return set_clues(posts, sets.dev if args.set == "dev" else sets.test)
    clues = load_clues(posts, since=args.since, full_cryptics_only=category == "guardian")
    if args.code_only and not args.include_test:  # so nobody tunes a check on them
        held_out = set(load_sets().test)
        clues = [c for c in clues if clue_key(c) not in held_out]
    if args.code_only and args.n is None:
        return clues
    return sample_clues(clues, args.n or SAMPLE_SIZE, args.seed)


def _count(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def _run_path(name_or_path: str) -> Path:
    path = Path(name_or_path)
    return path if path.is_file() else config.data_dir() / "runs" / f"{name_or_path}.jsonl"


def _mixed_models(rows: Sequence[ResultRow], path: Path) -> bool:
    """A run that used two models measures neither, so it isn't reported."""
    used = models_used(rows)
    if len(used) > 1:
        print(
            f"error: {path} has rows from more than one model ({', '.join(used)}), "
            "so it can't be reported. Start a new run with --name.",
            file=sys.stderr,
        )
    return len(used) > 1


def _solve_run(args: argparse.Namespace, clues: list[ParsedClue], out_path: Path) -> int:
    """Solve what is left of a run that uses a model."""
    try:
        toolbox = Toolbox(Dictionary.load(), Lexicon())
    except (LexiconNotFoundError, DictionaryNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    # One model per run, so its client is used directly: the gateway would switch.
    model, client = make_gateway().clients[0]
    llm = StopOnProviderFailure(client)
    used = models_used(read_jsonl(out_path, ResultRow)) if out_path.exists() else []
    if used and used != [model]:
        print(
            f"error: {out_path} was made with {', '.join(used)}, not {model}. Set "
            f"{config.MODELS_ENV_VAR} to the run's model, or start a new one with --name.",
            file=sys.stderr,
        )
        return 2

    print(
        f"Model: {model}. This run uses no other: when it runs out of quota, the run stops.",
        flush=True,
    )

    def make_solver(tb: Toolbox) -> SolvesClues:
        if args.model_alone:
            return ModelAlone(llm, tb)
        return Solver(llm, tb, fast_pass=not args.no_fast_pass, strategy=args.strategy)

    def progress(row: ResultRow, i: int, total: int) -> None:
        mark = "right" if row.right else "WRONG"
        print(
            f"[{i}/{total}] {row.status:<9} {mark}  {row.answer or '-':<12} "
            f"({row.expected})  {row.clue} ({row.enumeration})",
            flush=True,
        )

    try:
        run_evaluation(
            clues,
            make_solver,
            toolbox,
            out_path,
            reveal_every=args.reveal_every,
            on_row=progress,
            settings=_settings(args),
        )
    except RateLimitedError as exc:
        print(
            f"\nStopped: out of quota ({str(exc)[:160]}...).\n"
            "Progress is saved; run the same command again later to resume.",
            file=sys.stderr,
        )
    except ProviderFailedError as exc:
        print(
            f"\nStopped: the model call failed ({str(exc)[:160]}).\n"
            "Progress is saved; run the same command again to resume.",
            file=sys.stderr,
        )
    return 0


def _solve_code_only(args: argparse.Namespace, clues: list[ParsedClue], out_path: Path) -> int:
    if out_path.exists():
        print(
            f"error: {out_path} exists. Keep it to compare against: pick another --name, "
            "or add --report-only.",
            file=sys.stderr,
        )
        return 2
    try:
        dictionary, lexicon = Dictionary.load(), Lexicon()
    except (LexiconNotFoundError, DictionaryNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    def progress(i: int, total: int) -> None:
        if i % 500 == 0 or i == total:
            print(f"[{i}/{total}]", flush=True)

    run_code_only(
        clues,
        dictionary,
        lexicon,
        out_path,
        jobs=args.jobs,
        reveal_every=args.reveal_every,
        settings=_settings(args),
        on_progress=progress,
    )
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    out_path = config.data_dir() / "runs" / f"{_run_name(args)}.jsonl"
    try:
        clues = _eval_clues(args)
    except MissingCluesError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not args.report_only and drop_partial_line(out_path):
        print(f"Dropped an incomplete last line from {out_path}; that clue will be solved again.")
    if out_path.exists() and (made := _other_settings(args, read_jsonl(out_path, ResultRow))):
        print(
            f"error: {out_path} was made with other settings ({made}), not "
            f"({_settings(args)}). Use the same flags, or another --name.",
            file=sys.stderr,
        )
        return 2
    if not args.report_only:
        solve = _solve_code_only if args.code_only else _solve_run
        if code := solve(args, clues, out_path):
            return code
    if not out_path.exists():
        print(f"error: no results at {out_path}", file=sys.stderr)
        return 2
    keys = {clue_key(c) for c in clues}
    rows = [r for r in read_jsonl(out_path, ResultRow) if r.key in keys]
    if _mixed_models(rows, out_path):
        return 2
    print(f"\nRun: {out_path} ({len(rows)}/{len(clues)} clues)\n")
    if args.code_only:
        confirmed = [r for r in rows if r.status == "confirmed"]
        right = sum(r.right for r in confirmed)
        print(
            f"Code only: {len(confirmed)} confirmed, {right} right, {len(confirmed) - right} wrong"
        )
        for r in confirmed:
            if not r.right:
                print(f"  {r.clue} ({r.enumeration}): said {r.answer}, expected {r.expected}")
    else:
        print(format_report(summarise(rows, load_labels() if args.set else None)))
    return 0


def _compare(args: argparse.Namespace) -> int:
    runs = []
    for name in (args.before, args.after):
        path = _run_path(name)
        if not path.exists():
            print(f"error: no results at {path}", file=sys.stderr)
            return 2
        rows = read_jsonl(path, ResultRow)
        if _mixed_models(rows, path):
            return 2
        made = ", ".join(sorted({r.settings for r in rows if r.settings})) or "unrecorded"
        model = ", ".join(models_used(rows)) or "none"
        print(f"{path}: {len(rows)} clues, {made}, model {model}")
        runs.append(rows)
    print(format_comparison(compare(runs[0], runs[1])))
    return 0


def _sets(args: argparse.Namespace) -> int:
    posts_path = output_path(config.raw_dir(), SET_CATEGORY)
    if not posts_path.exists():
        print(f"error: no scraped clues at {posts_path}; run cryptic-agent scrape", file=sys.stderr)
        return 2
    posts = load_posts(posts_path)
    try:
        if args.action == "build":
            sets = build_sets(posts, seed=args.seed, cutoff=args.cutoff, until=args.until)
            args.out.write_text(sets.model_dump_json(indent=1) + "\n", encoding="utf-8")
            print(f"{len(sets.dev)} development and {len(sets.test)} test clues in {args.out}")
        else:
            urls = held_out_urls(posts, Lexicon(), load_sets().test)
            print("\n".join(sorted(urls)))
    except (MissingCluesError, LexiconNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _mcp(args: argparse.Namespace) -> int:
    try:
        asyncio.run(serve())
    except (LexiconNotFoundError, DictionaryNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)  # stderr: stdout belongs to the protocol
        return 2
    return 0


def _chat(args: argparse.Namespace) -> int:
    try:
        dictionary = Dictionary.load()
        Lexicon().close()  # each turn opens its own: fail now if it isn't built
    except (LexiconNotFoundError, DictionaryNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    llm = make_gateway()
    store, warning = connect_store(config.database_url())
    if warning:
        print(f"warning: {warning}", file=sys.stderr)
    app = create_app(Tutor(llm, dictionary, store=store, warning=warning))
    print(f"Cryptic clue tutor: http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


def _db(args: argparse.Namespace) -> int:
    store = Store(config.database_url())
    try:
        if args.action == "migrate":
            print(f"applied: {', '.join(store.migrate()) or 'nothing, already up to date'}")
        else:
            print(f"deleted {store.prune()} events from chats over 3 months old")
    except StoreError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cryptic-agent",
        description="Scrape, solve and evaluate UK cryptic crossword clues; serve them over MCP.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    scrape = subparsers.add_parser("scrape", help="Fetch Fifteensquared blog posts.")
    scrape.add_argument(
        "--category", required=True, help="Category slug, e.g. 'guardian/quick-cryptic'."
    )
    scrape.add_argument(
        "--pages",
        type=int,
        default=None,
        help=f"Pages to fetch, newest first ({MAX_PER_PAGE} each). "
        "Default: until reaching posts already saved (all of them on the first run).",
    )
    scrape.add_argument("--output", type=Path, default=None, help="Output .jsonl path.")
    scrape.set_defaults(handler=_scrape)

    ingest = subparsers.add_parser("ingest", help="Download reference data (word lists etc.).")
    ingest.add_argument(
        "--source",
        action="append",
        choices=sorted(SOURCES),
        help="Only this source (repeatable). Default: all.",
    )
    ingest.set_defaults(handler=_ingest)

    solve = subparsers.add_parser("solve", help="Solve a single clue.")
    solve.add_argument("--clue", required=True, help="Clue text without the enumeration.")
    solve.add_argument("--enumeration", required=True, help="Answer lengths, e.g. '7' or '3,4'.")
    solve.add_argument(
        "--pattern", default=None, help="Known letters from crossing answers, e.g. 'T?E?S?N'."
    )
    solve.add_argument("--quiet", action="store_true", help="Only print the verdict.")
    solve.add_argument(
        "--tokens", action="store_true", help="Show a call-by-call ledger of tokens used."
    )
    solve.add_argument(
        "--no-fast-pass", action="store_true", help="Skip the mechanical candidate search."
    )
    solve.add_argument(
        "--strategy",
        choices=["tiered", "agent"],
        default="tiered",
        help="tiered: code, then one call, then the agent (default). agent: always the agent.",
    )
    solve.set_defaults(handler=_solve)

    mcp = subparsers.add_parser(
        "mcp", help="Serve the solver's tools to Claude or another MCP client (stdio)."
    )
    mcp.set_defaults(handler=_mcp)

    chat = subparsers.add_parser("chat", help="Open the clue tutor: a chat in your browser.")
    chat.add_argument("--port", type=int, default=8000, help="Local port (default: 8000).")
    chat.set_defaults(handler=_chat)

    db = subparsers.add_parser("db", help="Set up or tidy the tutor's Postgres database.")
    db.add_argument(
        "action",
        choices=["migrate", "prune"],
        help="migrate: create or update the tables. prune: delete chats over 3 months old.",
    )
    db.set_defaults(handler=_db)

    evaluate = subparsers.add_parser("eval", help="Score the solver on real scraped clues.")
    evaluate.add_argument(
        "--n",
        type=_count,
        default=None,
        help=f"Clues to sample (default: {SAMPLE_SIZE}; with --code-only, all of them).",
    )
    evaluate.add_argument(
        "--set",
        choices=["dev", "test"],
        default=None,
        help="Use a fixed set instead of sampling (ignores --n, --category, --since, --seed).",
    )
    mode = evaluate.add_mutually_exclusive_group()
    mode.add_argument(
        "--model-alone",
        action="store_true",
        help="One model request per clue, with no tools or hints.",
    )
    mode.add_argument("--code-only", action="store_true", help="No model: tier 0 only.")
    evaluate.add_argument(
        "--include-test",
        action="store_true",
        help="Let --code-only run the test-set clues too (left out so nobody tunes on them).",
    )
    evaluate.add_argument(
        "--jobs", type=int, default=2, help="Processes for --code-only (default: 2)."
    )
    evaluate.add_argument(
        "--category",
        default="guardian",
        help="Scraped category to test on (default: guardian full cryptics, no Quiptic/Quick).",
    )
    evaluate.add_argument(
        "--since",
        type=date.fromisoformat,
        default=None,
        help="Only puzzles from this date (YYYY-MM-DD), e.g. ones newer than the lexicon.",
    )
    evaluate.add_argument("--seed", type=int, default=42, help="Seed for the sample.")
    evaluate.add_argument(
        "--name", default=None, help="Run name; results go to data/runs/<name>.jsonl."
    )
    evaluate.add_argument(
        "--reveal-every",
        type=int,
        default=None,
        help="Simulate crossing letters: reveal every Nth letter (2 = M?R?N?U?S).",
    )
    evaluate.add_argument(
        "--report-only", action="store_true", help="Summarise an existing run, solve nothing."
    )
    evaluate.add_argument(
        "--no-fast-pass", action="store_true", help="Skip the mechanical candidate search."
    )
    evaluate.add_argument(
        "--strategy",
        choices=["tiered", "agent"],
        default="tiered",
        help="tiered: code, then one call, then the agent (default). agent: always the agent.",
    )
    evaluate.set_defaults(handler=_evaluate)

    comparing = subparsers.add_parser("compare", help="Compare two saved eval runs, clue by clue.")
    comparing.add_argument("before", help="A run name (in data/runs) or a results file.")
    comparing.add_argument("after", help="The run to compare with it.")
    comparing.set_defaults(handler=_compare)

    sets = subparsers.add_parser("sets", help="The fixed development and test sets.")
    sets.add_argument(
        "action",
        choices=["build", "test-urls"],
        help="build: choose the sets again from the scraped clues. "
        "test-urls: print the puzzles that learning must leave out.",
    )
    sets.add_argument("--seed", type=int, default=SEED, help=f"Seed (default: {SEED}).")
    sets.add_argument(
        "--cutoff",
        type=date.fromisoformat,
        default=CUTOFF,
        help=f"Test puzzles are from this date on (default: {CUTOFF}).",
    )
    sets.add_argument(
        "--until",
        type=date.fromisoformat,
        default=UNTIL,
        help=f"Ignore puzzles newer than this (default: {UNTIL}).",
    )
    sets.add_argument("--out", type=Path, default=SETS_FILE, help="Where build writes.")
    sets.set_defaults(handler=_sets)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. `argv` defaults to sys.argv[1:]; tests pass it explicitly."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv(find_dotenv(usecwd=True))  # .env from where you run the command
    args = build_parser().parse_args(argv)
    handler: Handler = args.handler
    try:
        return handler(args)
    except JsonlError as exc:
        print(
            f"error: {str(exc).splitlines()[0]}. If a run was interrupted, run it again "
            "(without --report-only) to repair its last line.",
            file=sys.stderr,
        )
        return 2
    except (config.MissingAPIKeyError, config.ModelsSettingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
