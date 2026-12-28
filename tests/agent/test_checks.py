"""How checks are found and run, using dummy checks. The real ones have their own tests."""

import subprocess
import sys
from types import ModuleType

import pytest

from cryptic_agent.agent import checks
from cryptic_agent.agent.checks import Check, Context, collect, load_checks, run_check
from cryptic_agent.agent.parse import Definition, Evidence, Node, Quote, Technique, Words
from cryptic_agent.models import normalize_phrase
from cryptic_agent.tools.dictionary import Dictionary
from cryptic_agent.tools.wordplay import reverse_letters

CONTEXT = Context(clue="Rodents returning", answer="STAR", dictionary=Dictionary(["star", "rats"]))
RATS = Node(technique="synonym", words=Words.of("Rodents"), letters="RATS")


def reversal(letters: str) -> Node:
    return Node(
        technique="reversal", letters=letters, indicator=Words.of("returning"), children=(RATS,)
    )


def check_reversal(node: Node, context: Context) -> Evidence:
    letters = "".join(child.letters for child in node.children)
    made = reverse_letters(letters).reversed
    if made == node.letters:
        return Evidence(result="backed", tool="reverse_letters", call=letters, output=made)
    return Evidence(result="failed", tool="reverse_letters", call=letters, hint=made)


def check_quote(node: Node, context: Context) -> Evidence:
    """What the meaning checks will do: find each quote in the entry it names."""
    if context.define is None:
        return Evidence(result="no_tool", note="no dictionary installed")
    for quote in node.quotes:
        entry = context.define(quote.phrase).get(quote.entry, "")
        if normalize_phrase(quote.text) in normalize_phrase(entry):
            return Evidence(result="backed", tool="define", call=quote.phrase, output=quote.text)
    return Evidence(result="failed", tool="define", call=node.letters)


def module(name: str, **contents: object) -> ModuleType:
    made = ModuleType(name)
    vars(made).update(contents)
    return made


def test_a_check_is_registered_and_called() -> None:
    table = collect([module("letters", CHECKS={"reversal": check_reversal})])
    evidence = run_check(reversal("STAR"), CONTEXT, table)
    assert (evidence.result, evidence.call, evidence.output) == ("backed", "RATS", "STAR")
    wrong = run_check(reversal("TSAR"), CONTEXT, table)
    assert (wrong.result, wrong.hint) == ("failed", "STAR")


def test_a_technique_without_a_check_is_no_tool() -> None:
    evidence = run_check(RATS, CONTEXT, {})
    assert (evidence.result, evidence.note) == ("no_tool", "no tool checks synonym")


def test_mistakes_in_a_table_raise() -> None:
    table = {"reversal": check_reversal}
    with pytest.raises(ValueError, match="sound checks reversal too"):
        collect([module("letters", CHECKS=table), module("sound", CHECKS=table)])
    with pytest.raises(ValueError, match="unknown technique: 'reversals'"):
        collect([module("letters", CHECKS={"reversals": check_reversal})])
    with pytest.raises(TypeError, match="letters has no CHECKS"):
        collect([module("letters")])


def test_modules_in_the_folder_are_found(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path_factory.mktemp("checks")
    (folder / "dummy_for_test.py").write_text(
        "from cryptic_agent.agent.parse import Evidence\n"
        "CHECKS = {'other': lambda node, context: Evidence(result='no_tool', note='found')}\n"
    )
    (folder / "_helper.py").write_text("raise RuntimeError('helpers are not loaded')\n")
    monkeypatch.setattr(checks, "__path__", [str(folder)])
    load_checks.cache_clear()
    try:
        assert run_check(Node(technique="other", letters="A"), CONTEXT).note == "found"
    finally:
        load_checks.cache_clear()
        sys.modules.pop(f"{checks.__name__}.dummy_for_test", None)


def test_the_real_checks_load() -> None:
    load_checks.cache_clear()
    load_checks()  # raises if two modules clash


def test_importing_the_package_imports_no_check() -> None:
    code = (
        "import sys, cryptic_agent.agent.checks as c;"
        "print([m for m in sys.modules if m.startswith(c.__name__ + '.')])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "[]", result.stderr


def test_a_definition_is_checked_like_a_node_and_its_quote_is_carried() -> None:
    entries = {"stand in": {1: "a person who takes another's place", 2: "to deputise"}}
    context = Context(
        clue="Substitute found here",
        answer="STANDIN",
        enumeration="5,2",
        dictionary=Dictionary([]),
        define=lambda phrase: entries.get(phrase, {}),
    )

    def substitute(entry: int, text: str) -> Node:
        return context.definition_node(
            Definition(
                words=Words.of("Substitute"),
                position="start",
                quotes=(Quote(phrase="stand in", entry=entry, text=text),),
            )
        )

    table: dict[Technique, Check] = {"definition": check_quote}
    real = substitute(1, "takes another's place")
    assert (real.letters, real.reading, str(real.words)) == ("STANDIN", "STAND IN", "Substitute")
    assert run_check(real, context, table).result == "backed"
    assert run_check(substitute(2, "takes another's place"), context, table).result == "failed"
    assert run_check(substitute(1, "an invented quote"), context, table).result == "failed"
    assert run_check(real, CONTEXT, table).result == "no_tool"


def test_a_definitions_check_can_see_it_is_the_whole_clue() -> None:
    definition = Definition(words=Words.of("Rodents returning"), position="whole")
    assert CONTEXT.definition_node(definition).position == "whole"


@pytest.mark.parametrize("enumeration", ["", "7", "3,3", "5'2"])
def test_an_answer_is_only_spaced_when_the_enumeration_says_how(enumeration: str) -> None:
    context = Context(
        clue="x", answer="STANDIN", enumeration=enumeration, dictionary=Dictionary([])
    )
    definition = Definition(words=Words.of("x"), position="whole")
    assert context.definition_node(definition).reading is None
