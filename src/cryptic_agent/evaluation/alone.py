"""The model on its own: one request per clue, no tools and no fast-pass hints.

It is the yardstick for the solver with tools. The answer comes back as the same
worksheet, and the same verify() checks it afterwards, so both runs report how many
answers have every part backed.
"""

from dataclasses import dataclass

from pydantic import ValidationError

from cryptic_agent.agent.solver import METHOD, WORKSHEET_GUIDE, SolveResult, Step, clue_prompt
from cryptic_agent.agent.tools import Toolbox
from cryptic_agent.agent.verify import verify
from cryptic_agent.agent.worksheet import WORKSHEET_SCHEMA, Worksheet
from cryptic_agent.llm.client import (
    Effort,
    InvalidToolCallError,
    LLMClient,
    Message,
    RequestTooLargeError,
    StructuredOutputError,
    Usage,
)

PROMPT = (
    METHOD + "\n\nSolve the clue below and fill in the worksheet. You have no tools.\n"
) + WORKSHEET_GUIDE
# As the solver's first worksheet attempt, which was measured to work (WORKSHEET_ATTEMPTS).
EFFORT: Effort = "medium"
MAX_TOKENS = 6000


@dataclass
class ModelAlone:
    llm: LLMClient
    toolbox: Toolbox  # for checking the reply only; the model never sees it

    def solve(self, clue: str, enumeration: str, *, pattern: str | None = None) -> SolveResult:
        """A reply that can't be read is a miss for the model, and is recorded as one.

        Any other LLMError (network, key, quota) is raised: it says nothing about the
        clue, so the run stops and asks this clue again next time.
        """
        messages: list[Message] = [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": clue_prompt(clue, enumeration, pattern)},
        ]

        def failed(usage: Usage, model: str, error: str) -> SolveResult:
            steps = [Step("call", usage=usage, model=model)]
            return SolveResult(clue, enumeration, pattern, steps, None, None, usage, error=error)

        try:
            reply = self.llm.complete(
                messages, json_schema=WORKSHEET_SCHEMA, max_tokens=MAX_TOKENS, effort=EFFORT
            )
        except (StructuredOutputError, InvalidToolCallError, RequestTooLargeError) as exc:
            return failed(Usage(), "", str(exc))
        try:
            sheet = Worksheet.model_validate_json(reply.content)
        except ValidationError as exc:
            return failed(reply.usage, reply.model, str(exc))
        verdict = verify(
            sheet,
            clue,
            enumeration,
            self.toolbox.dictionary,
            pattern=pattern,
            lexicon=self.toolbox.lexicon,
            exclude_urls=self.toolbox.exclude_urls,
        )
        steps = [Step("call", usage=reply.usage, model=reply.model)]
        return SolveResult(clue, enumeration, pattern, steps, sheet, verdict, reply.usage)
