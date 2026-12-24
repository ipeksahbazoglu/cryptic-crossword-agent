"""The built-in practice clues: our own inventions, with their full parses."""

from functools import cache
from importlib import resources

from pydantic import BaseModel, ConfigDict, TypeAdapter

from cryptic_agent.agent.worksheet import Worksheet


class PracticeClue(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    clue: str
    enumeration: str
    worksheet: Worksheet


@cache
def practice_clues() -> tuple[PracticeClue, ...]:
    text = (
        resources.files("cryptic_agent.tutor")
        .joinpath("data/practice.json")
        .read_text(encoding="utf-8")
    )
    return TypeAdapter(tuple[PracticeClue, ...]).validate_json(text)
