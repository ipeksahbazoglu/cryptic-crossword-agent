import argparse
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from cryptic_agent import cli, config
from cryptic_agent.agent.solver import SolveResult
from cryptic_agent.agent.verify import Verdict
from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.evaluation.run import ResultRow
from cryptic_agent.jsonl import write_jsonl
from cryptic_agent.lexicon.sources import Source
from cryptic_agent.llm.client import ScriptedLLM, Usage, UsageTotals
from cryptic_agent.llm.gateway import ModelGateway
from cryptic_agent.scraper.client import CategoryNotFoundError, WordPressClient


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
    assert [name for name, _ in llm.clients] == ["groq:a"]
    assert "not groq:a" in capsys.readouterr().err
