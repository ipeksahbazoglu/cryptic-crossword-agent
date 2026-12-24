"""Which clue words are the definition, the indicators and the fodder of a parse.

The parse names phrases; the page needs word positions. When a word repeats, the
definition takes its own end of the clue first, then phrases that can only go in one
place, then the rest go as near as possible to the other half of their step.
"""

from typing import Literal

from cryptic_agent.agent.worksheet import Worksheet
from cryptic_agent.models import normalize_phrase

Part = Literal["definition", "indicator", "fodder"]
Highlights = dict[Part, list[int]]  # positions in clue.split()


def highlights(clue: str, worksheet: Worksheet) -> Highlights:
    # 'well-known' is one printed word but two words in a normalised phrase.
    words = [
        (w, i) for i, shown in enumerate(clue.split()) for w in normalize_phrase(shown).split()
    ]
    texts = [w for w, _ in words]
    used: set[int] = set()
    found: dict[Part, set[int]] = {"definition": set(), "indicator": set(), "fodder": set()}

    def places(phrase: list[str]) -> list[range]:
        spans = (range(i, i + len(phrase)) for i in range(len(texts) - len(phrase) + 1))
        return [s for s in spans if [texts[i] for i in s] == phrase and used.isdisjoint(s)]

    for d in worksheet.definitions:
        spots = places(normalize_phrase(d.text).split())
        if spots:
            spot = spots[-1 if d.position == "end" else 0]
            found["definition"].update(spot)
            if d.position != "whole":  # an &lit clue is its own wordplay too
                used.update(spot)

    todo: list[tuple[int, Part, list[str]]] = []
    for step, s in enumerate(worksheet.wordplay):
        if s.mechanism in ("double_definition", "cryptic_definition"):
            continue
        phrases: list[tuple[Part, str]] = [("fodder", s.fodder), ("indicator", s.indicator or "")]
        for part, text in phrases:
            for piece in text.replace("…", "...").split("..."):  # a split indicator
                phrase = normalize_phrase(piece).split()
                # A deletion's fodder ("documentaries aim") may be words from two places.
                pieces = [phrase] if places(phrase) else [[w] for w in phrase]
                todo += [(step, part, p) for p in pieces if p]

    placed: dict[int, list[int]] = {}  # each step's words so far
    while todo:
        item = min(todo, key=lambda t: (len(places(t[2])) or len(texts), -len(t[2])))
        todo.remove(item)
        step, part, phrase = item
        near = placed.setdefault(step, [])
        spots = places(phrase)
        if spots:  # else letters from an earlier step, or a synonym: not clue words
            spot = min(spots, key=lambda s: min((abs(i - j) for i in s for j in near), default=0))
            used.update(spot)
            near.extend(spot)
            found[part].update(spot)
    return {part: sorted({words[i][1] for i in spots}) for part, spots in found.items()}
