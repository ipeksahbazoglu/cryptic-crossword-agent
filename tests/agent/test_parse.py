"""The parse tree: what it can say, what it refuses, and its flat form. Clues are invented."""

import json
from typing import Any

import jsonschema
import pytest

from cryptic_agent.agent.parse import (
    CHILDREN,
    DEFINITIONS_ONLY,
    FLAT_PARSE_SCHEMA,
    PARSE_SCHEMA,
    TECHNIQUES,
    CheckedDefinition,
    CheckedNode,
    CheckedParse,
    Definition,
    Evidence,
    FlatNode,
    FlatParse,
    Node,
    Parse,
    Quote,
    Words,
    clue_tokens,
    find_words,
    flatten,
    from_worksheet,
    locate,
    unflatten,
)
from cryptic_agent.agent.worksheet import Worksheet


def leaf(technique: str, words: str, letters: str, **more: Any) -> dict[str, Any]:
    return {"technique": technique, "words": words, "letters": letters, **more}


def op(technique: str, letters: str, *children: dict[str, Any], **more: Any) -> dict[str, Any]:
    return {"technique": technique, "letters": letters, "children": children, **more}


def parse(
    answer: str,
    definitions: list[tuple[str, str]],
    wordplay: dict[str, Any],
    links: tuple[str, ...] = (),
) -> Parse:
    return Parse.model_validate(
        {
            "answer": answer,
            "definitions": [{"words": w, "position": p} for w, p in definitions],
            "wordplay": wordplay,
            "links": links,
        }
    )


COATS_CLUE = "Cat eating nothing with small garments"
COATS = parse(
    "COATS",
    [("garments", "end")],
    op(
        "charade",
        "COATS",
        op(
            "container",
            "COAT",
            leaf("literal", "Cat", "CAT"),
            leaf("abbreviation", "nothing", "O"),
            indicator="eating",
        ),
        leaf("abbreviation", "small", "S"),
    ),
    links=("with",),
)
STRAP_CLUE = "Afterthought about painting sent back with leather band"
STRAP = parse(
    "STRAP",
    [("leather band", "end")],
    op(
        "reversal",
        "STRAP",
        op(
            "container",
            "PARTS",
            leaf("abbreviation", "Afterthought", "PS"),
            leaf("synonym", "painting", "ART"),
            indicator="about",
        ),
        indicator="sent back",
    ),
    links=("with",),
)
LEVEL_CLUE = "Flat even"
LEVEL = parse(
    "LEVEL",
    [("Flat", "start"), ("even", "end")],
    {"technique": "double_definition", "letters": "LEVEL"},
)
CAR_CLUE = "Rug at 50% off for vehicle"
CAR = parse(
    "CAR",
    [("vehicle", "end")],
    op("deletion", "CAR", leaf("synonym", "Rug", "CARPET"), indicator="at 50% off"),
    links=("for",),
)
# Uses every optional field: a quote on a definition and on a node, a reading and a note.
QUOTE = {"phrase": "legend", "entry": 2, "text": "a very famous person"}
LEGEND_CLUE = "Star foot"
LEGEND = Parse.model_validate(
    {
        "answer": "LEGEND",
        "definitions": [{"words": "Star", "position": "start", "quotes": [QUOTE]}],
        "wordplay": op(
            "reread",
            "LEGEND",
            leaf("synonym", "foot", "LEGEND", reading="leg end", quotes=[QUOTE], note="a foot"),
            reading="leg end",
            note="the end of a leg",
        ),
    }
)
EXAMPLES = [
    (COATS_CLUE, COATS),
    (STRAP_CLUE, STRAP),
    (LEVEL_CLUE, LEVEL),
    (CAR_CLUE, CAR),
    (LEGEND_CLUE, LEGEND),
]


@pytest.mark.parametrize(("clue", "tree"), EXAMPLES)
def test_round_trip_through_both_forms(clue: str, tree: Parse) -> None:
    nested = tree.model_dump_json()
    jsonschema.validate(json.loads(nested), PARSE_SCHEMA)
    assert Parse.model_validate_json(nested) == tree

    flat = flatten(tree).model_dump_json()
    jsonschema.validate(json.loads(flat), FLAT_PARSE_SCHEMA)
    assert unflatten(FlatParse.model_validate_json(flat)) == tree


@pytest.mark.parametrize(("clue", "tree"), EXAMPLES)
def test_every_clue_word_can_be_traced_to_one_role(clue: str, tree: Parse) -> None:
    nodes = list(tree.wordplay.walk())
    roles = [d.words for d in tree.definitions] + list(tree.links)
    roles += [w for n in nodes for w in (n.words, n.indicator) if w]
    used = [i for words in roles for i in locate(clue, words) or ()]
    assert sorted(used) == list(range(len(clue_tokens(clue))))


def test_walk_goes_from_the_parts_up() -> None:
    assert [n.letters for n in COATS.wordplay.walk()] == ["CAT", "O", "COAT", "S", "COATS"]


# --- clue words --------------------------------------------------------------------


def test_numbers_signs_and_a_trailing_s_are_words() -> None:
    assert clue_tokens("Rug's at 50% off, £5!") == ("rug", "'s", "at", "50", "%", "off", "£", "5")
    assert clue_tokens("I’m o'clock ice-cream — setters'") == (
        "im", "oclock", "ice", "cream", "setters",
    )  # fmt: skip
    assert locate(CAR_CLUE, Words.of("at 50% off")) == (1, 2, 3, 4)
    assert locate("Cat's eating nothing", Words.of("Cat")) == (0,)


@pytest.mark.parametrize("text", ["'s", "’s", "'s eating"])
def test_a_trailing_s_can_be_named_alone(text: str) -> None:
    at = locate("Cat’s eating nothing", Words.of(text))
    assert at == ((1, 2) if "eating" in text else (1,))


def test_part_of_a_word_is_not_found() -> None:
    assert locate("I'm in Gateshead", Words.of("I")) is None
    assert locate("I'm in Gateshead", Words.of("Gates")) is None


def test_a_repeated_word_says_which_one_it_is() -> None:
    clue = "The dog and the cat"
    assert locate(clue, Words.of("the")) == (0,)
    assert locate(clue, Words.of("the^2")) == (3,)
    assert locate(clue, Words.of("the^3")) is None
    assert str(Words.of("the^2")) == "the^2"
    assert find_words(clue, "the", taken={0}) == Words(text="the", nth=2)
    assert find_words(clue, "bird") == Words(text="bird")


def test_an_instruction_can_be_in_two_places() -> None:
    clue = "Lots of jam for a lot of toast"
    assert locate(clue, Words.of("of ... for")) == (1, 3)
    assert locate(clue, Words.of("of … toast")) == (1, 7)
    assert locate(clue, Words.of("of^2 ... for")) is None
    assert locate(clue, Words.of("of jam ... of")) == (1, 2, 6)


def test_blank_words_are_refused() -> None:
    with pytest.raises(ValueError, match="no clue words"):
        Words.of(" ... ")


def test_parts_out_of_clue_order_are_children_in_answer_order() -> None:
    clue = "Favourite after vehicle for floor covering"
    tree = parse(
        "CARPET",
        [("floor covering", "end")],
        op(
            "charade",
            "CARPET",
            leaf("synonym", "vehicle", "CAR"),
            leaf("synonym", "Favourite", "PET"),
            indicator="after",
        ),
        links=("for",),
    )
    children = tree.wordplay.children
    assert "".join(c.letters for c in children) == "CARPET"
    assert [locate(clue, c.words) for c in children if c.words] == [(2,), (0,)]


# --- well-formed trees -------------------------------------------------------------


def test_every_technique_has_a_shape_the_types_accept() -> None:
    for technique in TECHNIQUES:
        if technique in DEFINITIONS_ONLY:
            node = Node(technique=technique, letters="A")
        elif technique in CHILDREN:
            part = Node(technique="literal", words=Words.of("a"), letters="A")
            children = (part,) * CHILDREN[technique][0]
            node = Node(technique=technique, letters="A", children=children, reading="a")
        else:
            node = Node(technique=technique, words=Words.of("a"), letters="A")
        both = tuple(Definition(words=Words.of(w), position="start") for w in "ab")
        assert Parse(answer="A", definitions=both, wordplay=node).wordplay == node


@pytest.mark.parametrize(
    ("wordplay", "error"),
    [
        (op("container", "CAT", leaf("literal", "cat", "CAT")), "container has 1 children"),
        (op("container", "CAT", *[leaf("literal", "cat", "CAT")] * 3), "container has 3 children"),
        (op("anagram", "ACT", words="cat"), "put cat in a child"),
        (op("anagram", "ACT"), "anagram has 0 children"),
        (op("synonym", "CAT", leaf("literal", "cat", "CAT")), "can't have children"),
        ({"technique": "synonym", "letters": "CAT"}, "needs the clue words"),
        (leaf("literal", "cat", "?!"), "no letters"),
        (leaf("synonym", "in front", "AHEAD", reading="a hat"), "doesn't spell"),
        (op("reread", "ACT", leaf("synonym", "do", "ACT")), "needs its reading"),
        (leaf("double_definition", "cat", "CAT"), "no words of its own"),
        ({"technique": "double_definition", "letters": "CAT"}, "two definitions"),
        (leaf("definition", "cat", "CAT"), "belongs in definitions"),
        (
            op("reversal", "TAC", {"technique": "cryptic_definition", "letters": "CAT"}),
            "can't be a child",
        ),
    ],
)
def test_malformed_trees_are_refused(wordplay: dict[str, Any], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        parse("CAT", [("pet", "end")], wordplay)


def test_three_definitions_can_be_placed() -> None:
    places = [("Flat", "start"), ("even", "middle"), ("storey", "end")]
    tree = parse("LEVEL", places, {"technique": "double_definition", "letters": "LEVEL"})
    form = json.loads(flatten(tree).model_dump_json())
    jsonschema.validate(form, FLAT_PARSE_SCHEMA)
    assert unflatten(FlatParse.model_validate(form)) == tree


def test_blank_optional_fields_mean_none() -> None:
    node = Node.model_validate(leaf("literal", "cat", "CAT", indicator="", reading=" "))
    assert (node.indicator, node.reading) == (None, None)


# --- the flat form -----------------------------------------------------------------


def flat(*nodes: tuple[int, tuple[int, ...]]) -> FlatParse:
    """Nodes as (id, children): a leaf if it has none."""
    return FlatParse(
        answer="A",
        definitions=(Definition(words=Words.of("x"), position="end"),),
        nodes=tuple(
            FlatNode(id=i, technique="reversal", letters="A", children=children)
            if children
            else FlatNode(id=i, technique="literal", letters="A", words=Words.of("a"))
            for i, children in nodes
        ),
    )


@pytest.mark.parametrize(
    ("nodes", "error"),
    [
        ((), "no wordplay nodes"),
        (((1, (2,)),), "there is no node 2"),
        (((1, ()), (1, ())), "same id"),
        (((1, (2, 2)), (2, ())), "child of both"),
        (((1, (2, 3)), (2, (4,)), (3, (4,)), (4, ())), "child of both"),
        (((1, ()), (2, ())), "nodes 1, 2 have no parent"),
        (((1, (1,)),), "nodes 1 form a cycle"),
        (((1, (2,)), (2, (1,))), "nodes 1, 2 form a cycle"),
        (((1, ()), (2, (3,)), (3, (2,))), "nodes 2, 3 form a cycle"),
    ],
)
def test_nodes_that_make_no_tree_are_refused(
    nodes: tuple[tuple[int, tuple[int, ...]], ...], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        unflatten(flat(*nodes))


def test_flat_nodes_can_come_in_any_order() -> None:
    form = flatten(COATS)
    shuffled = form.model_copy(update={"nodes": form.nodes[::-1]})
    assert unflatten(shuffled) == COATS


def test_an_operation_on_plain_clue_words_gets_its_literal_child() -> None:
    node = FlatNode(id=1, technique="anagram", letters="TREASON", words=Words.of("Senator"))
    form = flat().model_copy(update={"answer": "TREASON", "nodes": (node,)})
    root = unflatten(form).wordplay
    assert root.words is None
    assert [(c.technique, c.letters) for c in root.children] == [("literal", "SENATOR")]


def one_node(technique: str, words: str, letters: str) -> FlatParse:
    node = FlatNode.model_validate({"id": 1, **leaf(technique, words, letters, reading=letters)})
    return flat().model_copy(update={"answer": letters, "nodes": (node,)})


@pytest.mark.parametrize(
    ("technique", "words", "letters"),
    [
        ("reversal", "rats", "STAR"),
        ("hidden_word", "some cats even", "SEVEN"),
        ("letter_selection", "cold and tired", "CAT"),
        ("deletion", "goat", "OAT"),
        ("substitution", "goat", "BOAT"),
        ("letter_move", "able", "BALE"),
        ("reread", "leg end", "LEGEND"),
    ],
)
def test_words_whose_letters_make_the_result_become_a_literal(
    technique: str, words: str, letters: str
) -> None:
    (child,) = unflatten(one_node(technique, words, letters)).wordplay.children
    assert (child.technique, str(child.words)) == ("literal", words)


@pytest.mark.parametrize(
    ("technique", "words", "letters"),
    [
        ("homophone", "noticed", "SCENE"),
        ("reversal", "rodents", "STAR"),
        ("anagram", "animal", "ACT"),
        ("deletion", "rug", "CAR"),
        ("substitution", "vessel", "GOAT"),
        ("container", "cat", "COAT"),
    ],
)
def test_words_that_must_be_a_synonym_are_refused(technique: str, words: str, letters: str) -> None:
    with pytest.raises(ValueError, match=f"put {words} in a child.*synonym"):
        unflatten(one_node(technique, words, letters))


def test_nodes_nested_too_deep_are_refused() -> None:
    chain = [(i, (i + 1,)) for i in range(1, 3000)]
    with pytest.raises(ValueError, match="more than 20 deep"):
        unflatten(flat(*chain, (3000, ())))


def test_schemas_match_the_types_and_are_strict() -> None:
    def fields(schema: dict[str, Any]) -> set[str]:
        return set(schema["properties"])

    items = FLAT_PARSE_SCHEMA["properties"]
    assert fields(FLAT_PARSE_SCHEMA) == set(FlatParse.model_fields)
    assert fields(items["nodes"]["items"]) == set(FlatNode.model_fields)
    assert fields(items["definitions"]["items"]) == set(Definition.model_fields)
    assert fields(items["nodes"]["items"]["properties"]["quotes"]["items"]) == set(
        Quote.model_fields
    )
    assert fields(PARSE_SCHEMA) == set(Parse.model_fields)
    assert fields(PARSE_SCHEMA["$defs"]["node"]) == set(Node.model_fields)

    def strict(part: object) -> None:
        if isinstance(part, dict):
            if part.get("type") == "object":
                assert part["additionalProperties"] is False
                assert set(part["required"]) == set(part["properties"])
            for value in part.values():
                strict(value)

    strict(FLAT_PARSE_SCHEMA)
    strict(PARSE_SCHEMA)
    assert "$ref" not in json.dumps(FLAT_PARSE_SCHEMA)


# --- evidence ----------------------------------------------------------------------

BACKED = Evidence(result="backed", tool="thesaurus", call="garments", output="coats")
NO_TOOL = Evidence(result="no_tool")


def with_evidence(node: Node, evidence: Evidence) -> CheckedNode:
    return CheckedNode.of(node, evidence, [with_evidence(c, evidence) for c in node.children])


def checked(tree: Parse, evidence: Evidence, **more: Any) -> CheckedParse:
    return CheckedParse(
        answer=tree.answer,
        definitions=tuple(CheckedDefinition.of(d, evidence) for d in tree.definitions),
        wordplay=with_evidence(tree.wordplay, evidence),
        links=tree.links,
        **more,
    )


def test_a_checked_parse_is_the_same_tree_with_evidence() -> None:
    result = checked(STRAP, BACKED, status="valid")
    assert [n.letters for n in result.wordplay.walk()] == ["PS", "ART", "PARTS", "STRAP"]
    assert result.unbacked() == []
    assert CheckedParse.model_validate_json(result.model_dump_json()) == result


def test_valid_cannot_be_claimed_without_backing() -> None:
    with pytest.raises(ValueError, match="every part backed"):
        checked(COATS, NO_TOOL, status="valid")
    with pytest.raises(ValueError, match="no problems"):
        checked(COATS, BACKED, status="valid", problems=("no role: with",))
    assert len(checked(COATS, NO_TOOL, status="partly_backed").unbacked()) == 6
    checked(COATS, BACKED, status="valid", notes=("small is used twice",))
    dog = COATS.model_copy(update={"answer": "DOG"})
    with pytest.raises(ValueError, match="wordplay for DOG, not COATS"):
        checked(dog, BACKED, status="valid")
    checked(dog, BACKED, status="partly_backed")


@pytest.mark.parametrize(
    "fields",
    [
        {"result": "backed", "tool": "thesaurus", "call": "garments"},
        {"result": "backed", "tool": "thesaurus", "output": "coats"},
        {"result": "failed", "tool": "thesaurus"},
        {"result": "failed", "call": "garments"},
    ],
)
def test_evidence_names_its_tool_and_call(fields: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="needs the tool"):
        Evidence.model_validate(fields)


# --- old worksheets ----------------------------------------------------------------


def worksheet(
    answer: str,
    definitions: list[tuple[str, str]],
    *steps: tuple[str, str | None, str, str],
    links: tuple[str, ...] = (),
) -> Worksheet:
    return Worksheet.model_validate(
        {
            "answer": answer,
            "definitions": [{"text": t, "position": p} for t, p in definitions],
            "wordplay": [
                {"mechanism": m, "indicator": i, "fodder": f, "produces": p, "explanation": "why"}
                for m, i, f, p in steps
            ],
            "link_words": links,
            "confidence": "pencilled",
            "alternatives": [],
        }
    )


def shape(node: Node) -> Any:
    """(technique, letters, words or children), to compare trees at a glance."""
    inside = str(node.words) if node.words else [shape(c) for c in node.children]
    return (node.technique, node.letters, inside)


def test_worksheet_with_one_step() -> None:
    old = worksheet("TREASON", [("crime", "end")], ("anagram", "arranged", "Senator", "TREASON"))
    new = from_worksheet(old, "Senator arranged crime")
    assert shape(new.wordplay) == ("anagram", "TREASON", [("literal", "SENATOR", "Senator")])
    assert new.wordplay.indicator == Words.of("arranged")
    assert new.wordplay.note == "why"


def test_worksheet_parts_become_a_charade() -> None:
    old = worksheet(
        "CARPETS",
        [("Rugs", "start")],
        ("charade", None, "vehicle", "CAR"),
        ("charade", None, "pet", "PET"),
        ("charade", None, "second", "S"),
    )
    assert shape(from_worksheet(old, "Rugs vehicle pet second").wordplay) == (
        "charade",
        "CARPETS",
        [("synonym", "CAR", "vehicle"), ("literal", "PET", "pet"), ("abbreviation", "S", "second")],
    )


def test_worksheet_step_on_an_earlier_steps_letters() -> None:
    old = worksheet(
        "PAN",
        [("Cooker", "start")],
        ("deletion", "endless", "plant", "PLAN"),
        ("deletion", "not large", "PLAN", "PAN"),
    )
    root = from_worksheet(old, "Cooker endless plant not large").wordplay
    inner = ("deletion", "PLAN", [("literal", "PLANT", "plant")])
    assert shape(root) == ("deletion", "PAN", [inner])


def test_worksheet_deletion_naming_the_letters_lost() -> None:
    old = worksheet("OAT", [("grain", "end")], ("deletion", "without", "G goat", "OAT"))
    assert shape(from_worksheet(old, "G goat without grain").wordplay) == (
        "deletion",
        "OAT",
        [("literal", "GOAT", "goat"), ("literal", "G", "G")],
    )


def test_worksheet_reversal_of_a_synonym_shows_the_synonym() -> None:
    old = worksheet("STAR", [("Celebrity", "start")], ("reversal", "returning", "rodents", "STAR"))
    assert shape(from_worksheet(old, "Celebrity rodents returning").wordplay) == (
        "reversal",
        "STAR",
        [("synonym", "RATS", "rodents")],
    )


@pytest.mark.parametrize(
    ("mechanism", "indicator", "fodder", "answer", "clue"),
    [
        ("homophone", "reportedly", "noticed", "SCENE", "View reportedly noticed"),
        ("container", "eating", "Cat nothing", "COAT", "Cat eating nothing in garment"),
        ("deletion", "almost", "Bird", "TER", "Bird almost river"),
        ("deletion", "almost", "Sea bird", "TER", "Sea bird almost river"),
    ],
)
def test_worksheet_steps_with_hidden_letters_are_not_guessed(
    mechanism: str, indicator: str, fodder: str, answer: str, clue: str
) -> None:
    old = worksheet(answer, [("x", "start")], (mechanism, indicator, fodder, answer))
    root = from_worksheet(old, clue).wordplay
    assert (root.technique, root.note) == ("other", f"{mechanism}: why")
    assert (root.words, root.indicator) == (Words.of(fodder), Words.of(indicator))


def test_worksheet_whole_clue_techniques() -> None:
    double = worksheet(
        "LEVEL",
        [("Flat", "start"), ("even", "end")],
        ("double_definition", None, "Flat even", "LEVEL"),
    )
    assert shape(from_worksheet(double, LEVEL_CLUE).wordplay) == ("double_definition", "LEVEL", [])

    lit = worksheet(
        "TREASON",
        [("Senator arranged", "whole")],
        ("anagram", "arranged", "Senator", "TREASON"),
    )
    root = from_worksheet(lit, "Senator arranged").wordplay
    assert (root.technique, root.children[0].technique) == ("and_lit", "anagram")

    bare = from_worksheet(worksheet("LEVEL", [("Flat", "start")]), LEVEL_CLUE).wordplay
    assert (bare.technique, bare.note) == ("other", "no wordplay given")


def test_worksheet_repeated_words_get_a_role_each() -> None:
    clue = "Act wild with cat in a mad act"
    old = worksheet(
        "CAT",
        [("act", "end")],
        ("anagram", "wild", "Act", "CAT"),
        links=("with", "in"),
    )
    new = from_worksheet(old, clue)
    assert new.definitions[0].words == Words(text="act", nth=2)
    assert new.wordplay.children[0].words == Words(text="Act")
