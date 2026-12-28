import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from cryptic_agent import cli, config
from cryptic_agent.agent.solver import SolveResult
from cryptic_agent.agent.verify import Verdict
from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.evaluation.alone import PROMPT
from cryptic_agent.evaluation.run import ResultRow, clue_key
from cryptic_agent.evaluation.sets import EvalSets
from cryptic_agent.jsonl import read_jsonl, write_jsonl
from cryptic_agent.lexicon.sources import Source
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.llm.client import (
    Completion,
    LLMError,
    ScriptedLLM,
    StructuredOutputError,
    Usage,
    UsageTotals,
)
from cryptic_agent.llm.gateway import ModelGateway
from cryptic_agent.models import RawPost
from cryptic_agent.scraper.client import CategoryNotFoundError, WordPressClient
from cryptic_agent.tools.dictionary import Dictionary


@pytest.fixture(autouse=True)
def _isolate_from_real_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # main() loads .env from the working directory; run from an empty temp dir
    # so a developer's real .env never leaks into tests.
    monkeypatch.chdir(tmp_path)
    # Never the real database: nothing listens here.
    monkeypatch.setenv("CRYPTIC_AGENT_DATABASE_URL", "postgresql://127.0.0.1:1/nowhere")


def test_help_lists_all_commands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--help"])

    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    for command in ("scrape", "ingest", "solve", "chat", "db", "eval"):
        assert command in out


def test_no_command_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main([])

    assert exc_info.value.code == 2


def test_parser_applies_types_and_defaults() -> None:
    args = cli.build_parser().parse_args(["eval", "--n", "10", "--reveal-every", "2"])

    assert args.n == 10
    assert args.reveal_every == 2
    assert args.seed == 42
    assert args.report_only is False


def test_missing_api_key_is_reported_without_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def needs_key(args: argparse.Namespace) -> int:
        config.get_api_key()
        return 0

    monkeypatch.delenv(config.API_KEY_ENV_VAR, raising=False)
    # Stand in for a real command that needs the key.
    monkeypatch.setattr(cli, "_solve", needs_key)

    assert cli.main(["solve", "--clue", "Senator arranged crime", "--enumeration", "7"]) == 2
    assert f"{config.API_KEY_ENV_VAR} is not set" in capsys.readouterr().err


def test_solve_shows_the_worksheet_and_the_error_that_came_after_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sheet = Worksheet(
        answer="TREASON",
        definitions=[],
        wordplay=[],
        link_words=[],
        confidence="pencilled",
        alternatives=[],
    )
    verdict = Verdict(answer="TREASON", status="pencilled", checks=[])
    kept = SolveResult("x", "7", None, [], sheet, verdict, Usage(), error="503 down", tier=1)
    for name in ("Dictionary", "Lexicon", "Toolbox", "make_gateway"):
        monkeypatch.setattr(cli, name, MagicMock())
    monkeypatch.setattr(
        cli, "Solver", MagicMock(return_value=MagicMock(solve=lambda *a, **k: kept))
    )
    monkeypatch.setattr(cli.make_gateway.return_value, "totals", UsageTotals())  # type: ignore[attr-defined]

    assert cli.main(["solve", "--clue", "Senator arranged crime", "--enumeration", "7"]) == 0

    printed = capsys.readouterr()
    assert "TREASON  [PENCILLED]  (tier 1" in printed.out
    assert "503 down" in printed.err


class _StubWordPress(WordPressClient):
    def __init__(self) -> None:
        pass

    def resolve_category_id(self, slug: str) -> int:
        if slug == "missing":
            raise CategoryNotFoundError("no Fifteensquared category with slug 'missing'")
        return 56

    def iter_posts(
        self, category_id: int, *, max_pages: int | None, per_page: int = 100
    ) -> Iterator[dict[str, Any]]:
        yield {
            "id": 1,
            "date": "2026-09-19T08:20:11",
            "link": "https://fifteensquared.net/1/",
            "title": {"rendered": "Guardian Quick Cryptic 129"},
            "content": {"rendered": "<p>clue</p>"},
        }


def test_scrape_writes_to_data_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "WordPressClient", _StubWordPress)
    monkeypatch.setenv(config.DATA_DIR_ENV_VAR, str(tmp_path / "data"))

    assert cli.main(["scrape", "--category", "guardian/quick-cryptic"]) == 0

    assert (tmp_path / "data" / "raw" / "guardian_quick-cryptic.jsonl").exists()
    assert "Fetched 1 posts (1 new)" in capsys.readouterr().out


def test_scrape_unknown_category_is_a_clean_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "WordPressClient", _StubWordPress)

    assert cli.main(["scrape", "--category", "missing"]) == 2
    assert "no Fifteensquared category" in capsys.readouterr().err


def test_ingest_without_big_sources_skips_the_lexicon_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake_fetch(source: Source, dest_dir: Path) -> Path:
        path = dest_dir / source.filename
        dest_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        return path

    monkeypatch.setattr(cli, "fetch", fake_fetch)
    monkeypatch.setenv(config.DATA_DIR_ENV_VAR, str(tmp_path / "data"))

    assert cli.main(["ingest", "--source", "ukacd"]) == 0

    out = capsys.readouterr().out
    assert "ukacd:" in out
    assert "lexicon not built" in out


def test_eval_runs_with_different_settings_get_different_files() -> None:
    def name(*flags: str) -> str:
        return cli._run_name(cli.build_parser().parse_args(["eval", *flags]))

    names = {
        name(),
        name("--no-fast-pass"),
        name("--strategy", "agent"),
        name("--reveal-every", "2"),
        name("--n", "30"),
        name("--seed", "7"),
    }

    assert len(names) == 6  # no two runs share a results file
    assert name("--name", "mine", "--no-fast-pass") == "mine"


def test_chat_without_data_is_explained(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(config.DATA_DIR_ENV_VAR, str(tmp_path / "empty"))

    assert cli.main(["chat"]) == 2
    assert "ingest" in capsys.readouterr().err


def saved_row(model: str, key: str = "k", right: bool = True) -> ResultRow:
    return ResultRow(
        key=key,
        clue="c",
        enumeration="7",
        kind="anagram",
        expected="TREASON",
        answer="TREASON",
        status="pencilled",
        right=right,
        tokens=1,
        tool_calls=0,
        seconds=1.0,
        models=[model],
    )


def test_set_runs_are_named_by_set_mode_and_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(config.MODELS_ENV_VAR, raising=False)

    def name(*flags: str) -> str:
        return cli._run_name(cli.build_parser().parse_args(["eval", *flags]))

    assert name("--set", "dev").startswith("dev-tiered-groq_")
    assert name("--set", "test", "--model-alone").startswith("test-alone-groq_")
    assert name("--code-only") == "code-only-guardian-all"


def test_compare_two_saved_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_jsonl(tmp_path / "a.jsonl", [saved_row("m", right=False)])
    write_jsonl(tmp_path / "b.jsonl", [saved_row("m")])

    assert cli.main(["compare", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")]) == 0
    assert "Right: gained 1, lost 0, unchanged 0" in capsys.readouterr().out


def test_a_run_with_two_models_is_not_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_jsonl(tmp_path / "a.jsonl", [saved_row("m1", "x"), saved_row("m2", "y")])

    assert cli.main(["compare", str(tmp_path / "a.jsonl"), str(tmp_path / "a.jsonl")]) == 2
    assert "more than one model (m1, m2)" in capsys.readouterr().err


def test_eval_pins_one_model_and_will_not_resume_another(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    llm = ModelGateway([("groq:a", ScriptedLLM([])), ("gemini:b", ScriptedLLM([]))])
    monkeypatch.setattr(cli, "make_gateway", lambda: llm)
    monkeypatch.setattr(cli, "Dictionary", MagicMock())
    monkeypatch.setattr(cli, "Lexicon", MagicMock())
    out = tmp_path / "r.jsonl"
    write_jsonl(out, [saved_row("gemini:b")])
    args = cli.build_parser().parse_args(["eval", "--model-alone"])

    assert cli._solve_run(args, [], out) == 2
    assert "not groq:a" in capsys.readouterr().err


@dataclass
class Offline:
    """eval wired to the fixture lexicon, a scripted model and invented clues."""

    llm: ScriptedLLM
    runs: Path


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lexicon_path: Path) -> Offline:
    llm = ScriptedLLM([])
    monkeypatch.setenv(config.DATA_DIR_ENV_VAR, str(tmp_path))
    monkeypatch.delenv(config.MODELS_ENV_VAR, raising=False)
    monkeypatch.setenv(config.API_KEY_ENV_VAR, "not-a-real-key")
    gateway = ModelGateway([("groq:a", llm), ("gemini:b", ScriptedLLM([]))])
    monkeypatch.setattr(cli, "make_gateway", lambda: gateway)
    monkeypatch.setattr(cli, "Lexicon", lambda: Lexicon(lexicon_path))
    dictionary = MagicMock()
    dictionary.load.return_value = Dictionary(["treason", "senator"])
    monkeypatch.setattr(cli, "Dictionary", dictionary)
    (tmp_path / "raw").mkdir()
    write_jsonl(tmp_path / "raw" / "guardian.jsonl", [blog(1), blog(2)])
    sets = EvalSets(
        seed=1, cutoff=date(2026, 1, 1), until=date(2026, 2, 1), dev=[key(1)], test=[key(2)]
    )
    monkeypatch.setattr(cli, "load_sets", lambda: sets)
    monkeypatch.setattr(cli, "load_labels", lambda: {key(1): ["anagram"]})
    return Offline(llm, tmp_path / "runs")


def blog(number: int) -> RawPost:
    row = f"| 1 | Senator arranged <u>crime</u> {'z' * number} (7) | Answer TREASON |\n"
    return RawPost(
        id=number,
        date=datetime(2026, 1, number),
        url=f"https://p/{number}",
        title="Guardian",
        content_markdown="| | | |\n| --- | --- | --- |\n" + row,
    )


def key(number: int) -> str:
    return f"https://p/{number}#1-?"


def evaluate(*flags: str) -> int:
    return cli.main(["eval", "--name", "r", "--jobs", "1", *flags])  # fixtures, one process


def test_eval_set_dev_and_set_test_load_their_own_clues(offline: Offline) -> None:
    def keys(*flags: str) -> list[str]:
        args = cli.build_parser().parse_args(["eval", *flags])
        return [clue_key(c) for c in cli._eval_clues(args)]

    assert keys("--set", "dev") == [key(1)]
    assert keys("--set", "test") == [key(2)]
    # Code only leaves the test clues out unless asked.
    assert keys("--code-only") == [key(1)]
    assert sorted(keys("--code-only", "--include-test")) == [key(1), key(2)]
    assert keys("--code-only", "--set", "test", "--include-test") == [key(2)]


def test_code_only_refuses_the_test_set_unless_asked(
    offline: Offline, capsys: pytest.CaptureFixture[str]
) -> None:
    assert evaluate("--code-only", "--set", "test") == 2
    assert "--include-test" in capsys.readouterr().err


def test_model_alone_asks_the_model_once_without_tools(
    offline: Offline, capsys: pytest.CaptureFixture[str]
) -> None:
    offline.llm.replies = [Completion("junk", [], "stop", Usage(1, 1), model="groq:a")]

    assert evaluate("--set", "dev", "--model-alone") == 0

    (request,) = offline.llm.requests
    assert request["tools"] is None
    assert request["messages"][0]["content"] == PROMPT
    out = capsys.readouterr().out
    assert "Model: groq:a. This run uses no other" in out
    assert "By technique" in out


def test_a_provider_failure_saves_nothing_so_the_run_resumes(
    offline: Offline, capsys: pytest.CaptureFixture[str]
) -> None:
    offline.llm.replies = [LLMError("503")]

    evaluate("--set", "dev", "--strategy", "agent")

    assert "the model call failed (503)" in capsys.readouterr().err
    assert not (offline.runs / "r.jsonl").exists()


@pytest.mark.parametrize(
    ("first", "then"),
    [
        (["--model-alone"], []),
        (["--code-only"], ["--model-alone"]),
        (["--code-only"], []),
        ([], ["--reveal-every", "2"]),
        ([], ["--code-only"]),
    ],
)
def test_a_name_is_not_reused_for_other_settings(
    first: list[str], then: list[str], offline: Offline, capsys: pytest.CaptureFixture[str]
) -> None:
    offline.llm.replies = [StructuredOutputError("junk")] * 8
    assert evaluate("--set", "dev", *first) == 0
    calls = len(offline.llm.requests)

    for extra in ([], ["--report-only"]):
        assert evaluate("--set", "dev", *then, *extra) == 2
        assert "made with other settings" in capsys.readouterr().err
    assert len(offline.llm.requests) == calls


def test_a_run_from_before_settings_were_stored_is_still_read(
    offline: Offline, capsys: pytest.CaptureFixture[str]
) -> None:
    old = saved_row("groq:a", key(1)).model_dump_json(exclude={"settings", "requests"})
    offline.runs.mkdir()
    (offline.runs / "r.jsonl").write_text(old + "\n")

    assert evaluate("--set", "dev", "--report-only") == 0
    assert evaluate("--set", "dev", "--model-alone", "--report-only") == 2


def test_eval_does_not_report_a_run_with_two_models(
    offline: Offline, capsys: pytest.CaptureFixture[str]
) -> None:
    offline.runs.mkdir()
    write_jsonl(offline.runs / "r.jsonl", [saved_row("m1", key(1)), saved_row("m2", key(1))])

    assert evaluate("--set", "dev", "--report-only") == 2
    assert "more than one model" in capsys.readouterr().err


def test_a_half_written_line_is_explained_then_repaired_on_resume(
    offline: Offline, capsys: pytest.CaptureFixture[str]
) -> None:
    offline.runs.mkdir()
    out = offline.runs / "r.jsonl"
    out.write_text(saved_row("groq:a", key(9)).model_dump_json() + '\n{"key": "half')

    assert cli.main(["compare", "r", "r"]) == 2
    assert evaluate("--set", "dev", "--report-only") == 2
    assert capsys.readouterr().err.count("run it again") == 2

    offline.llm.replies = [StructuredOutputError("junk")]
    assert evaluate("--set", "dev", "--model-alone", "--name", "other") == 0
    offline.llm.replies = [StructuredOutputError("junk")] * 4
    assert evaluate("--set", "dev", "--strategy", "agent") in (0, 2)
    assert "Dropped an incomplete last line" in capsys.readouterr().out
    assert [r.key for r in read_jsonl(out, ResultRow)] == [key(9), key(1)]


def test_a_set_run_is_named_for_the_model_it_really_uses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(config.MODELS_ENV_VAR, raising=False)
    monkeypatch.delenv(config.API_KEY_ENV_VAR, raising=False)
    monkeypatch.setenv(config.GEMINI_KEY_ENV_VAR, "not-a-real-key")

    args = cli.build_parser().parse_args(["eval", "--set", "dev"])

    assert cli._run_name(args).startswith("dev-tiered-gemini_")


def test_code_only_names_say_what_was_run_and_n_must_be_positive() -> None:
    def name(*flags: str) -> str:
        return cli._run_name(cli.build_parser().parse_args(["eval", "--code-only", *flags]))

    assert name("--since", "2026-01-01") == "code-only-guardian-all-since2026-01-01"
    assert name("--include-test") == "code-only-guardian-all-with-test"
    with pytest.raises(SystemExit):
        name("--n", "0")
