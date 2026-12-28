"""The model-alone run, the code-only run and comparing two runs."""

from pathlib import Path

import pytest

from cryptic_agent.agent.tools import Toolbox
from cryptic_agent.agent.worksheet import WORKSHEET_SCHEMA, Worksheet
from cryptic_agent.evaluation.alone import ModelAlone
from cryptic_agent.evaluation.code_only import run_code_only
from cryptic_agent.evaluation.compare import compare, format_comparison
from cryptic_agent.evaluation.run import ResultRow, format_report, run_evaluation, summarise
from cryptic_agent.jsonl import read_jsonl
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.llm.client import (
    Completion,
    LLMError,
    RateLimitedError,
    ScriptedLLM,
    StructuredOutputError,
    Usage,
)
from cryptic_agent.tools.dictionary import Dictionary
from tests.evaluation.test_evaluation import clue, row

SHEET = Worksheet(
    answer="TREASON",
    definitions=[],
    wordplay=[],
    link_words=[],
    confidence="confirmed",
    alternatives=[],
)


def reply(content: str = SHEET.model_dump_json()) -> Completion:
    return Completion(content, [], "stop", Usage(100, 50), model="groq:m")


def toolbox(lexicon: Lexicon) -> Toolbox:
    return Toolbox(Dictionary(["treason", "eros", "rose", "ores"]), lexicon)


def alone(llm: ScriptedLLM, lexicon: Lexicon, out: Path, numbers: range) -> list[ResultRow]:
    clues = [clue(n, "anagram") for n in numbers]
    return run_evaluation(clues, lambda tb: ModelAlone(llm, tb), toolbox(lexicon), out)


def test_model_alone_is_one_request_with_no_tools_or_hints(
    lexicon: Lexicon, tmp_path: Path
) -> None:
    llm = ScriptedLLM([reply()])

    rows = alone(llm, lexicon, tmp_path / "r.jsonl", range(1))

    (request,) = llm.requests
    assert request["tools"] is None
    assert request["json_schema"] == WORKSHEET_SCHEMA
    assert request["messages"][-1]["content"] == "Clue: clue 0 (7)"
    assert (rows[0].right, rows[0].requests, rows[0].models) == (True, 1, ["groq:m"])
    assert rows[0].status == "pencilled"  # verify() found no parts to back it


def test_an_unreadable_reply_is_a_recorded_miss(lexicon: Lexicon, tmp_path: Path) -> None:
    llm = ScriptedLLM([reply("not json"), StructuredOutputError("json_validate_failed")])

    rows = alone(llm, lexicon, tmp_path / "r.jsonl", range(2))

    assert [(r.status, r.right, r.requests) for r in rows] == [("error", False, 1)] * 2


@pytest.mark.parametrize("failure", [RateLimitedError("per day"), LLMError("503")])
def test_a_failed_call_stops_the_run_and_the_clue_is_asked_again(
    failure: LLMError, lexicon: Lexicon, tmp_path: Path
) -> None:
    out = tmp_path / "r.jsonl"
    with pytest.raises(type(failure)):
        alone(ScriptedLLM([reply(), failure]), lexicon, out, range(2))
    assert len(read_jsonl(out, ResultRow)) == 1

    assert len(alone(ScriptedLLM([reply()]), lexicon, out, range(2))) == 2


def test_report_shows_backed_share_and_requests() -> None:
    rows = [
        row("anagram", "confirmed", True).model_copy(update={"requests": 3}),
        row("anagram", "pencilled", True).model_copy(update={"requests": 1}),
    ]

    report = format_report(summarise(rows))

    assert "Fully backed    1/2    50.0%" in report
    assert "Requests: 4 (2.0 per clue)" in report


def test_code_only_counts_confirmed_and_hides_the_clues_own_puzzle(
    lexicon: Lexicon, tmp_path: Path
) -> None:
    anagram = clue(1, "anagram", "EROS").model_copy(update={"clue_text": "Love god's broken rose"})
    plain = clue(2, "unmarked")
    out = tmp_path / "r.jsonl"

    rows = run_code_only([anagram, plain], toolbox(lexicon).dictionary, lexicon, out)

    assert [(r.status, r.right) for r in rows] == [("confirmed", True), ("unsolved", False)]
    assert [(r.requests, r.tokens, r.models) for r in rows] == [(0, 0, [])] * 2
    assert read_jsonl(out, ResultRow) == rows


def test_compare_lists_what_was_gained_and_lost() -> None:
    def named(key: str, status: str, right: bool) -> ResultRow:
        return row("anagram", status, right).model_copy(update={"key": key, "clue": key})

    before = [named("a", "pencilled", False), named("b", "confirmed", True)]
    before += [named("c", "pencilled", True), named("gone", "pencilled", True)]
    after = [named("a", "confirmed", True), named("b", "pencilled", False)]
    after += [named("c", "pencilled", True)]

    found = compare(before, after)

    assert (found.shared, found.only_before, found.only_after) == (3, 1, 0)
    assert [b.key for _, b in found.right.gained] == ["a"]
    assert [b.key for _, b in found.right.lost] == ["b"]
    assert found.right.unchanged == found.backed.unchanged == 1
    report = format_comparison(found)
    assert "Right: gained 1, lost 1, unchanged 1" in report
    assert "b (7) [TREASON]: TREASON confirmed -> SENATOR pencilled" in report
