"""Checks: code that backs one step of a parse with a tool's output.

To add a check, write a module in this folder with a function and a CHECKS table. Nothing
else needs editing: every module here is found the first time a check is run.

    # checks/letters.py
    from cryptic_agent.agent.checks import Check, Context
    from cryptic_agent.agent.parse import Evidence, Node, Technique
    from cryptic_agent.tools.wordplay import reverse_letters

    def check_reversal(node: Node, context: Context) -> Evidence:
        letters = "".join(child.letters for child in node.children)
        made = reverse_letters(letters).reversed
        if made == node.letters:
            return Evidence(result="backed", tool="reverse_letters", call=letters, output=made)
        return Evidence(result="failed", tool="reverse_letters", call=letters, hint=made)

    CHECKS: dict[Technique, Check] = {"reversal": check_reversal}

What a check can rely on:
  - Judge this node only. Take its children's letters as given: they have their own evidence.
  - The node has the right parts for its technique (parse.CHILDREN), and letters are A-Z.
  - `node.words` and `node.indicator` are as printed ("at 50% off"). `parse.clue_tokens`
    splits them, keeping numbers and signs; `parse.locate` says where they are in the clue.
  - A definition arrives as a DefinitionNode: technique "definition", the answer as its
    letters, and its `position` ("whole" for an &lit).
  - `backed` and `failed` both name the tool and its `call`; `backed` also needs its output.
  - `no_tool` means code can't tell (no data, no entry). `failed` means it looked and it's wrong.
  - Pass `context.exclude_urls` to every lookup of past clues.

A technique has one check, in one module. Two modules claiming the same one is an error.
A module whose name starts with "_" is a helper and needs no CHECKS.
"""

import importlib
import pkgutil
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from types import ModuleType
from typing import Any, get_args

from cryptic_agent.agent.parse import Definition, DefinitionNode, Evidence, Node, Technique
from cryptic_agent.lexicon.store import Lexicon
from cryptic_agent.models import enumeration_lengths
from cryptic_agent.tools.dictionary import Dictionary


@dataclass(frozen=True, kw_only=True)
class Context:
    """The clue a node belongs to, and what a check may look things up in.

    A lookup that is None isn't installed: a check that needs it returns `no_tool`.
    """

    clue: str  # without its enumeration
    answer: str  # letters only
    dictionary: Dictionary
    enumeration: str = ""  # "3,4"
    definitions: tuple[Definition, ...] = ()  # all of them, for a double definition
    lexicon: Lexicon | None = None
    exclude_urls: Collection[str] = ()
    # Each lookup's result type belongs to the PR that adds it, so it is Any here.
    define: Callable[[str], Any] | None = None  # numbered dictionary entries
    sounds: Callable[[str], Any] | None = None  # pronunciations with their accent
    setter: str | None = None  # the setter's name, if known: "me" can mean it

    def definition_node(self, definition: Definition) -> DefinitionNode:
        """A definition as the node its check gets: its words should mean the answer."""
        return DefinitionNode(
            position=definition.position,
            words=definition.words,
            letters=self.answer,
            reading=self._spaced_answer(),
            quotes=definition.quotes,
        )

    def _spaced_answer(self) -> str | None:
        """STANDIN for "5,2" -> 'STAND IN': a dictionary needs the spaces."""
        try:
            lengths = enumeration_lengths(self.enumeration)
        except ValueError:  # blank, or something like "1'1,4"
            return None
        if len(lengths) < 2 or sum(lengths) != len(self.answer):
            return None
        ends = [sum(lengths[: i + 1]) for i in range(len(lengths))]
        return " ".join(self.answer[e - n : e] for e, n in zip(ends, lengths, strict=True))


Check = Callable[[Node, Context], Evidence]


def collect(modules: Iterable[ModuleType]) -> dict[Technique, Check]:
    """The modules' CHECKS as one table. A mistake here would only show as `no_tool` on every
    clue, so it raises instead."""
    checks: dict[Technique, Check] = {}
    for module in modules:
        if not hasattr(module, "CHECKS"):
            raise TypeError(f"{module.__name__} has no CHECKS table")
        for technique, check in module.CHECKS.items():
            if technique not in get_args(Technique):
                raise ValueError(f"{module.__name__} checks an unknown technique: {technique!r}")
            if technique in checks:
                raise ValueError(f"{module.__name__} checks {technique} too")
            checks[technique] = check
    return checks


@cache
def load_checks() -> Mapping[Technique, Check]:
    """Every check in this folder. Read on first use, so importing this package runs none."""
    names = sorted(m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith("_"))
    return collect(importlib.import_module(f"{__name__}.{name}") for name in names)


def run_check(
    node: Node, context: Context, checks: Mapping[Technique, Check] | None = None
) -> Evidence:
    """Evidence for this node alone. A technique nobody checks gives `no_tool`."""
    check = (load_checks() if checks is None else checks).get(node.technique)
    if check is None:
        return Evidence(result="no_tool", note=f"no tool checks {node.technique}")
    return check(node, context)
