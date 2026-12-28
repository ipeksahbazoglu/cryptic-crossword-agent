"""One clue's parse as a tree, and the evidence that backs it (docs/spec.md, "The parse").

    Parse         answer, definitions, a wordplay tree of Nodes, link words
    Evidence      what one tool said about one node or definition
    CheckedParse  the same tree with Evidence on every node and definition, and a status
    FlatParse     the tree as a list of nodes with ids, for models that can't write recursion

These types only say what a parse claims. Building one rejects a malformed tree (a container
with one child, a cycle), never a wrong claim: that is for the checks (agent/checks).

Every node is one of two kinds, so a check always knows where to look:
  - a leaf takes its letters from clue `words` and has no children: abbreviation "small" -> S
  - an operation works on its children's letters and has no words of its own. Even an anagram
    of plain clue words has a `literal` child holding them.
CHILDREN says which is which, and in what order an operation's children come. That order is
the operation's, not the clue's: `locate` says where in the clue any words are.
"""

import re
import unicodedata
from collections.abc import Collection, Iterator
from typing import Annotated, Any, Literal, Self, cast, get_args

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

from cryptic_agent.agent.worksheet import STRING, Worksheet, WorksheetStep, _strict
from cryptic_agent.models import normalize_answer, strip_accents

Technique = Literal[
    # Leaves: clue words -> letters.
    "literal",  # the words' own letters
    "synonym",
    "abbreviation",
    "setter",  # I, me, my, I'm, or the setter's name
    "foreign_word",  # no tool planned
    "cross_reference",  # another clue's answer: no tool planned
    # Operations: see CHILDREN.
    "charade",
    "container",
    "anagram",
    "hidden_word",
    "letter_selection",  # first, last, alternate, middle or outer letters
    "reversal",
    "deletion",
    "substitution",
    "letter_move",
    "homophone",
    "spoonerism",
    "reread",  # the same letters spaced as other words: `reading` says which
    # The whole clue: only at the top of the tree.
    "and_lit",
    "double_definition",
    "cryptic_definition",
    # Anything this list lacks. It may have words, children, both or neither.
    "other",
    # Never in the tree: how a Definition reaches its check (checks.Context.definition_node).
    "definition",
]
TECHNIQUES: tuple[Technique, ...] = tuple(t for t in get_args(Technique) if t != "definition")

_MANY = 99
_MAX_DEPTH = 20  # real clues need about 5; this keeps bad input off Python's recursion limit
# Operation -> fewest and most children, with the order they come in.
CHILDREN: dict[Technique, tuple[int, int]] = {
    "charade": (2, _MANY),  # in answer order, even if the clue has them in another
    "container": (2, 2),  # the outer part, then the one inside it
    "anagram": (1, _MANY),  # any order
    "hidden_word": (1, _MANY),  # clue order, as for the next two
    "letter_selection": (1, _MANY),
    "reversal": (1, _MANY),  # joined first, then reversed
    "deletion": (1, 2),  # the word, then the letters taken out if the clue names them
    "substitution": (1, 3),  # the word, then the new letters; or the word, the old, the new
    "letter_move": (1, 1),
    "homophone": (1, _MANY),  # the words that sound like it
    "spoonerism": (1, _MANY),  # the words before their sounds are swapped
    # The reread node must carry the reading. A child that means those words ("attacker" ->
    # the rapist) has the same letters, and may repeat the reading to look its meaning up.
    "reread": (1, _MANY),
    "and_lit": (1, 1),  # the clue's real wordplay
}
# The definitions do all the work, so these have no words and no children.
DEFINITIONS_ONLY: tuple[Technique, ...] = ("double_definition", "cryptic_definition")
WHOLE_CLUE: tuple[Technique, ...] = ("and_lit", *DEFINITIONS_ONLY)


# --- clue words --------------------------------------------------------------------

# A trailing 's is its own word: in "Cat's eating nothing", CAT is "Cat" and 's is a link.
# So is one with nothing before it, since that is how a link or phrase names it.
_TOKEN = re.compile(
    r"(?:(?<=[a-z0-9])|(?<!\S))'s(?![a-z0-9])|[a-z0-9]+(?:'(?!s(?![a-z0-9]))[a-z0-9]+)*|[^\sa-z0-9]"
)


def _is_sign(char: str) -> bool:
    """£, +, % and the like stand for letters or are part of an instruction ("50% off").
    A backtick (Sk) is only a misprinted apostrophe."""
    category = unicodedata.category(char)
    return char in "%&@#*" or (category.startswith("S") and category != "Sk")


def clue_tokens(text: str) -> tuple[str, ...]:
    """The words of a clue, each of which needs a role. Numbers and signs count as words:
    "Rug's at 50% off" -> rug, 's, at, 50, %, off."""
    found = _TOKEN.findall(strip_accents(text).lower().replace("’", "'"))
    return tuple(
        token if token == "'s" else token.replace("'", "")
        for token in found
        if token[-1].isalnum() or _is_sign(token)
    )


class Words(BaseModel):
    """Some words of the clue, exactly as printed.

    "of ... for" is an instruction in two places. `nth` picks one when the clue repeats
    them: "the^2" is the second "the". Written as that one string in JSON.

    Whole words only: "I" is not found in "I'm", nor "Gates" in "Gateshead". Each part that
    uses such a word names all of it, which counts as a word used twice: a note, not a fault.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    nth: int = Field(default=1, ge=1)

    @classmethod
    def of(cls, text: str) -> Self:
        """'the^2' -> the second "the"."""
        match = re.fullmatch(r"(.*)\^(\d+)", text.strip(), re.DOTALL)
        return cls(text=match[1], nth=int(match[2])) if match else cls(text=text.strip())

    @model_validator(mode="before")
    @classmethod
    def _from_string(cls, value: Any) -> Any:
        if isinstance(value, str):
            words = cls.of(value)
            return {"text": words.text, "nth": words.nth}
        return value

    @model_validator(mode="after")
    def _not_blank(self) -> Self:
        if not clue_tokens(self.text):
            raise ValueError(f"no clue words in {self.text!r}")
        return self

    @model_serializer
    def _to_string(self) -> str:
        return str(self)

    def __str__(self) -> str:
        return self.text if self.nth == 1 else f"{self.text}^{self.nth}"


def locate(clue: str, words: Words) -> tuple[int, ...] | None:
    """Which of the clue's tokens these are, counting from 0, or None if they aren't there."""
    tokens = clue_tokens(clue)
    pieces = [clue_tokens(p) for p in words.text.replace("…", "...").split("...")]
    found: list[int] = []
    start, skip = 0, words.nth - 1  # nth counts the first piece; the rest follow it
    for piece in filter(None, pieces):
        ends = range(start + len(piece), len(tokens) + 1)
        at = [end for end in ends if tokens[end - len(piece) : end] == piece]
        if len(at) <= skip:
            return None
        start, skip = at[skip], 0
        found.extend(range(start - len(piece), start))
    return tuple(found)


def find_words(clue: str, text: str, taken: Collection[int] = ()) -> Words:
    """`text` as Words, choosing the first place in the clue that isn't already `taken`.

    For text that doesn't say which: old worksheets, bloggers' explanations. Falls back to
    the first place, or to words that aren't in the clue at all, for a check to report.
    """
    words = Words(text=text.strip())
    while (at := locate(clue, words)) is not None:
        if not set(at) & set(taken):
            return words
        words = Words(text=words.text, nth=words.nth + 1)
    return Words(text=text.strip())


# --- the parse ---------------------------------------------------------------------


def _letters(text: str) -> str:
    letters = normalize_answer(text)
    if not letters:
        raise ValueError(f"no letters in {text!r}")
    return letters


Letters = Annotated[str, AfterValidator(_letters)]  # 'Stand-in' -> 'STANDIN'


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Quote(_Frozen):
    """Words the model says are in a dictionary entry. Code looks `phrase` up again and
    looks for `text` in that entry, so a quote is a claim until a check has found it."""

    phrase: str  # what was looked up: the clue's words, or the answer
    entry: int  # its number in what define() returned
    text: str


class Definition(_Frozen):
    words: Words
    position: Literal["start", "middle", "end", "whole"]  # middle: of three definitions
    quotes: tuple[Quote, ...] = ()


class _NodeFields(_Frozen):
    technique: Technique
    letters: Letters  # what this node makes
    words: Words | None = None  # a leaf's clue words
    indicator: Words | None = None
    reading: str | None = None  # the letters as words, where spacing matters: "the rapist"
    quotes: tuple[Quote, ...] = ()
    note: str | None = None  # the model's reason. Never evidence.

    @field_validator("words", "indicator", "reading", mode="before")
    @classmethod
    def _blank_is_none(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def _reading_spells_the_letters(self) -> Self:
        if self.reading is not None and normalize_answer(self.reading) != self.letters:
            raise ValueError(f"reading {self.reading!r} doesn't spell {self.letters}")
        return self


class Node(_NodeFields):
    children: tuple["Node", ...] = ()

    @model_validator(mode="after")
    def _has_the_right_parts(self) -> Self:
        name, count = self.technique, len(self.children)
        if name == "other":
            return self
        if name in CHILDREN:
            fewest, most = CHILDREN[name]
            if self.words:
                raise ValueError(
                    f"{name} works on its children: put {self.words} in a child, such as a "
                    "literal, or a synonym with the letters it stands for"
                )
            if not fewest <= count <= most:
                need = f"{fewest}" if fewest == most else f"{fewest} or more"
                raise ValueError(f"{name} has {count} children, but needs {need}")
        elif count:
            raise ValueError(f"{name} can't have children")
        elif name in DEFINITIONS_ONLY and self.words:
            raise ValueError(f"{name} has no words of its own: they are the definitions'")
        elif name not in DEFINITIONS_ONLY and not self.words:
            raise ValueError(f"{name} needs the clue words it comes from")
        if name == "reread" and self.reading is None:
            raise ValueError("reread needs its reading: the letters as other words")
        return self

    def walk(self) -> Iterator[Self]:
        """Every node under this one, then this one: the order a solver works in."""
        for child in self.children:
            yield from cast(Self, child).walk()  # a CheckedNode's children are CheckedNodes
        yield self


class DefinitionNode(Node):
    """A definition as its check gets it (checks.Context.definition_node)."""

    technique: Technique = "definition"
    position: Literal["start", "middle", "end", "whole"]


def _check_whole_clue(root: Node, definitions: Collection[Definition]) -> None:
    """What the root and the definitions must agree on."""
    for node in root.walk():
        if node.technique == "definition":
            raise ValueError("a definition belongs in definitions, not in the wordplay")
        if node.technique in WHOLE_CLUE and node is not root:
            raise ValueError(f"{node.technique} is the whole clue, so it can't be a child")
    if root.technique == "double_definition" and len(definitions) < 2:
        raise ValueError("double_definition needs two definitions")


class Parse(_Frozen):
    answer: Letters
    definitions: tuple[Definition, ...] = Field(min_length=1)
    wordplay: Node
    links: tuple[Words, ...] = ()

    @model_validator(mode="after")
    def _whole_clue(self) -> Self:
        _check_whole_clue(self.wordplay, self.definitions)
        return self


# --- evidence ----------------------------------------------------------------------


class Evidence(_Frozen):
    """What one tool said about one node or definition. Written by code, never by the model."""

    result: Literal["backed", "failed", "no_tool"]
    tool: str = ""  # "thesaurus"
    call: str = ""  # what it was asked: "garments"
    output: str = ""  # the part of its answer that backs the claim: "coats"
    hint: str = ""  # for a failure, the nearest thing that would work
    note: str = ""  # for the reader: a trimmed definition, the accent matched, why no tool

    @model_validator(mode="after")
    def _backing_is_shown(self) -> Self:
        if self.result != "no_tool" and not (self.tool and self.call):
            raise ValueError(f"{self.result} needs the tool and what it was asked")
        if self.result == "backed" and not self.output:
            raise ValueError("backed needs the tool's output")
        return self


class CheckedDefinition(Definition):
    evidence: Evidence

    @classmethod
    def of(cls, definition: Definition, evidence: Evidence) -> Self:
        return cls(**{**dict(definition), "evidence": evidence})


class CheckedNode(Node):
    children: tuple["CheckedNode", ...] = ()
    evidence: Evidence

    @classmethod
    def of(cls, node: Node, evidence: Evidence, children: Collection["CheckedNode"] = ()) -> Self:
        return cls(**{**dict(node), "children": tuple(children), "evidence": evidence})


Status = Literal["valid", "partly_backed", "doesnt_fit"]


class CheckedParse(Parse):
    definitions: tuple[CheckedDefinition, ...] = Field(min_length=1)
    wordplay: CheckedNode
    status: Status
    problems: tuple[str, ...] = ()  # about the whole clue, such as a word with no role
    notes: tuple[str, ...] = ()  # worth telling, but no fault: a word used twice

    def unbacked(self) -> list[CheckedDefinition | CheckedNode]:
        """The parts no tool backs."""
        parts: list[CheckedDefinition | CheckedNode] = [*self.definitions, *self.wordplay.walk()]
        return [part for part in parts if part.evidence.result != "backed"]

    @model_validator(mode="after")
    def _valid_means_backed(self) -> Self:
        if self.status == "valid" and (self.problems or self.unbacked()):
            raise ValueError("valid needs every part backed and no problems")
        if self.status == "valid" and self.wordplay.letters != self.answer:
            raise ValueError(f"valid needs wordplay for {self.answer}, not {self.wordplay.letters}")
        return self


# --- the flat form -----------------------------------------------------------------


class FlatNode(_NodeFields):
    id: int
    children: tuple[int, ...] = ()


class FlatParse(_Frozen):
    answer: str
    definitions: tuple[Definition, ...]
    nodes: tuple[FlatNode, ...]  # any order; the root is the one that is nobody's child
    links: tuple[Words, ...] = ()


def flatten(parse: Parse) -> FlatParse:
    nodes: list[FlatNode] = []

    def add(node: Node) -> int:
        children = tuple(add(child) for child in node.children)
        fields = {name: getattr(node, name) for name in _NodeFields.model_fields}
        nodes.append(FlatNode(**fields, id=len(nodes) + 1, children=children))
        return len(nodes)

    add(parse.wordplay)
    return FlatParse(
        answer=parse.answer,
        definitions=parse.definitions,
        nodes=tuple(nodes),
        links=parse.links,
    )


def unflatten(flat: FlatParse) -> Parse:
    """The tree. Raises ValueError, worded for the model, if the nodes don't form one.

    Models write "anagram of Senator" as one node. If the words' own letters can make the
    node's, it gets the literal child they stand for. Otherwise ("rodents" reversed is STAR)
    the words are a synonym only the model can name, so the node is refused.
    """
    if not flat.nodes:
        raise ValueError("no wordplay nodes")
    by_id = {node.id: node for node in flat.nodes}
    if len(by_id) != len(flat.nodes):
        raise ValueError("two nodes have the same id")
    parents: dict[int, int] = {}
    for node in flat.nodes:
        for child in node.children:
            if child not in by_id:
                raise ValueError(f"node {node.id} has child {child}, but there is no node {child}")
            if child in parents:
                raise ValueError(f"node {child} is a child of both {parents[child]} and {node.id}")
            parents[child] = node.id
    roots = [node for node in flat.nodes if node.id not in parents]
    if len(roots) > 1:
        ids = ", ".join(str(node.id) for node in roots)
        raise ValueError(f"nodes {ids} have no parent: join them in one node, such as a charade")

    built: set[int] = set()

    def build(node: FlatNode, depth: int = 1) -> Node:
        if depth > _MAX_DEPTH:
            raise ValueError(f"nodes are more than {_MAX_DEPTH} deep")
        built.add(node.id)
        fields = {name: getattr(node, name) for name in _NodeFields.model_fields}
        children = tuple(build(by_id[child], depth + 1) for child in node.children)
        if node.words and not children and _can_make(node.technique, node.words, node.letters):
            children = (_literal(node.words),)
            fields["words"] = None
        return Node(**fields, children=children)

    # Each node has one parent at most, so any the root doesn't reach are in a cycle.
    root = build(roots[0]) if roots else None
    if root is None or len(built) < len(by_id):
        circle = ", ".join(str(i) for i in by_id if i not in built)
        raise ValueError(f"nodes {circle} form a cycle: a node can't be under itself")
    return Parse(answer=flat.answer, definitions=flat.definitions, wordplay=root, links=flat.links)


def _can_make(technique: Technique, words: Words, made: str) -> bool:
    """Could this operation turn the words' own letters into `made`? No for sounds, which
    letters can't settle."""
    letters = normalize_answer(words.text)
    match technique:
        case "anagram" | "letter_move":
            return sorted(letters) == sorted(made)
        case "hidden_word":
            return made in letters or made[::-1] in letters
        case "reversal":
            return letters[::-1] == made
        case "letter_selection" | "deletion":
            return _drops_to(letters, made)
        case "substitution":
            changed = sum(a != b for a, b in zip(letters, made, strict=False))
            return len(letters) == len(made) and changed == 1
        case "reread":
            return letters == made
        case _:
            return False


def _literal(words: Words) -> Node:
    return Node(technique="literal", words=words, letters=words.text)


# --- JSON schemas for models -------------------------------------------------------
# Hand-written, like WORKSHEET_SCHEMA: strict mode accepts a narrower dialect than pydantic
# emits. FLAT_PARSE_SCHEMA is the one every provider takes; PARSE_SCHEMA needs recursion.

_TEXT_OR_NULL: dict[str, Any] = {"type": ["string", "null"]}
_QUOTES: dict[str, Any] = {
    "type": "array",
    "items": _strict({"phrase": STRING, "entry": {"type": "integer"}, "text": STRING}),
}
_NODE: dict[str, Any] = {
    "technique": {"type": "string", "enum": list(TECHNIQUES)},
    "letters": STRING,
    "words": _TEXT_OR_NULL,
    "indicator": _TEXT_OR_NULL,
    "reading": _TEXT_OR_NULL,
    "quotes": _QUOTES,
    "note": _TEXT_OR_NULL,
}
_ANSWER_AND_DEFINITIONS: dict[str, Any] = {
    "answer": STRING,
    "definitions": {
        "type": "array",
        "items": _strict(
            {
                "words": STRING,
                "position": {"type": "string", "enum": ["start", "middle", "end", "whole"]},
                "quotes": _QUOTES,
            }
        ),
    },
}
_LINKS: dict[str, Any] = {"type": "array", "items": STRING}
_ID: dict[str, Any] = {"type": "integer"}

FLAT_PARSE_SCHEMA: dict[str, Any] = _strict(
    {
        **_ANSWER_AND_DEFINITIONS,
        "nodes": {
            "type": "array",
            "items": _strict({"id": _ID, **_NODE, "children": {"type": "array", "items": _ID}}),
        },
        "links": _LINKS,
    }
)
PARSE_SCHEMA: dict[str, Any] = {
    **_strict({**_ANSWER_AND_DEFINITIONS, "wordplay": {"$ref": "#/$defs/node"}, "links": _LINKS}),
    "$defs": {
        "node": _strict({**_NODE, "children": {"type": "array", "items": {"$ref": "#/$defs/node"}}})
    },
}


# --- old worksheets ----------------------------------------------------------------


def from_worksheet(worksheet: Worksheet, clue: str) -> Parse:
    """An old flat worksheet as a tree. Raises ValueError if a part has no words or letters.

    A worksheet never says what a synonym stood for on the way ("noticed" is SEEN, which
    sounds like SCENE). A step that hides such letters becomes `other`, with its old
    mechanism in the note, rather than a guess.
    """
    taken: set[int] = set()

    def words(text: str) -> Words:
        found = find_words(clue, text, taken)
        taken.update(locate(clue, found) or ())
        return found

    definitions = []
    for d in worksheet.definitions:
        before_end = range(len(clue_tokens(clue)) - len(clue_tokens(d.text)))
        found = find_words(clue, d.text, before_end if d.position == "end" else ())
        if d.position != "whole":  # an &lit clue's words are all used again in the wordplay
            taken.update(locate(clue, found) or ())
        definitions.append(Definition(words=found, position=d.position))
    steps = [s for s in worksheet.wordplay if s.mechanism not in DEFINITIONS_ONLY]
    # Steps nothing has worked on yet, in order. The last ones standing make the answer.
    loose: list[Node] = []
    for step in steps:
        fodder = normalize_answer(step.fodder)
        # Fodder that is in the clue is clue words; otherwise it may be an earlier step's letters.
        in_clue = clue_tokens(step.fodder) and locate(clue, Words(text=step.fodder))
        earlier = next((n for n in loose if not in_clue and n.letters == fodder), None)
        if earlier:
            loose.remove(earlier)
        indicator = words(step.indicator) if step.indicator and step.indicator.strip() else None
        # "G goat": a word and the letters it loses.
        pieces = sorted(step.fodder.split(), key=lambda p: len(normalize_answer(p)), reverse=True)
        named = len(pieces) == 2 and normalize_answer(pieces[1]) and step.mechanism == "deletion"
        if earlier:
            loose.append(_from_step(step, indicator, None, (earlier,)))
        elif named and _drops_to(normalize_answer(pieces[0]), normalize_answer(step.produces)):
            both = tuple(_literal(words(piece)) for piece in pieces)
            loose.append(_from_step(step, indicator, None, both))
        else:
            source = words(step.fodder)
            children = (_literal(source),) if fodder else ()  # "50" has no letters of its own
            loose.append(_from_step(step, indicator, source, children))

    answer = _letters(worksheet.answer)
    only = next((s for s in worksheet.wordplay if s.mechanism in DEFINITIONS_ONLY), None)
    if len(loose) == 1:
        root = loose[0]
    elif loose:
        joins = "".join(n.letters for n in loose) == answer
        root = Node(
            technique="charade" if joins else "other", letters=answer, children=tuple(loose)
        )
    elif only and not (only.mechanism == "double_definition" and len(definitions) < 2):
        root = Node(
            technique=cast(Technique, only.mechanism), letters=answer, note=only.explanation or None
        )
    else:
        root = Node(technique="other", letters=answer, note="no wordplay given")
    if loose and any(d.position == "whole" for d in definitions):
        root = Node(technique="and_lit", letters=answer, children=(root,))
    links = tuple(words(w) for w in worksheet.link_words if clue_tokens(w))
    return Parse(answer=answer, definitions=tuple(definitions), wordplay=root, links=links)


def _from_step(
    step: WorksheetStep, indicator: Words | None, source: Words | None, children: tuple[Node, ...]
) -> Node:
    """One worksheet step. `source` is its clue words, or None if it works on an earlier
    step's node; `children` is the same thing as nodes."""
    made = _letters(step.produces)
    common: dict[str, Any] = {
        "letters": made,
        "indicator": indicator,
        "note": step.explanation or None,
    }
    letters = [child.letters for child in children]

    if step.mechanism == "charade" and source:
        # A worksheet doesn't tell these apart; short ones are nearly always abbreviations.
        technique: Technique = "abbreviation" if len(made) < 3 else "synonym"
        return Node(**common, technique="literal" if letters == [made] else technique, words=source)
    if step.mechanism in ("anagram", "hidden_word") and children:
        return Node(**common, technique=step.mechanism, children=children)
    if step.mechanism in ("acrostic", "alternation") and children:
        return Node(**common, technique="letter_selection", children=children)
    if step.mechanism == "reversal":
        if source and letters != [made[::-1]]:  # so it reverses a synonym
            children = (Node(technique="synonym", words=source, letters=made[::-1]),)
        return Node(**common, technique="reversal", children=children)
    if step.mechanism == "deletion" and children and _drops_to(letters[0], made):
        return Node(**common, technique="deletion", children=children)

    common["note"] = f"{step.mechanism}: {step.explanation}".removesuffix(": ")
    return Node(**common, technique="other", words=source, children=() if source else children)


def _drops_to(word: str, left: str) -> bool:
    """Can some letters be taken out of `word`, but not all, to leave `left` in order?"""
    rest = iter(word)
    return len(left) < len(word) and all(letter in rest for letter in left)
