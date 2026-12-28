"""LLMClient for Google's Gemini API, through its OpenAI-compatible endpoint.

Three things differ from Groq:

  - Gemini signs its tool calls and refuses a history that comes back without the
    signature. Its own signature is returned as it came (`ToolCall.extra`). A call
    another model made has none, so it gets the placeholder Google gives for that.
  - A reply that breaks the JSON schema arrives as an ordinary reply, so it is checked here.
  - Hidden thinking counts towards the reply's token limit, so small limits are raised.
"""

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx2 as httpx  # what the OpenAI SDK uses
import jsonschema
import openai

from cryptic_agent import config
from cryptic_agent.llm.client import (
    MINUTE_LIMIT_WAIT,
    Completion,
    Effort,
    LLMError,
    Message,
    RateLimitedError,
    RequestTooLargeError,
    StructuredOutputError,
    TokenBudget,
    UsageTotals,
    to_completion,
)

logger = logging.getLogger(__name__)

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
UNSIGNED = {"google": {"thought_signature": "skip_thought_signature_validator"}}
MIN_REPLY_TOKENS = 16_000


@dataclass
class GeminiClient:
    model: str = config.GEMINI_MODEL
    api_key: str | None = None
    max_retries: int = 2  # each retry counts against a small daily allowance
    timeout: float = 120.0
    http_client: httpx.Client | None = None
    budget: TokenBudget = field(default_factory=TokenBudget)  # only its sleep: no rate headers
    totals: UsageTotals = field(default_factory=UsageTotals)

    def __post_init__(self) -> None:
        self._client = openai.OpenAI(
            api_key=self.api_key or config.get_api_key(config.GEMINI_KEY_ENV_VAR),
            base_url=BASE_URL,
            max_retries=self.max_retries,
            timeout=self.timeout,
            http_client=self.http_client,
        )

    def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        json_schema: Mapping[str, Any] | None = None,
        max_tokens: int = 4096,
        effort: Effort | None = None,
    ) -> Completion:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [_signed(m) for m in messages],
            "max_completion_tokens": max(max_tokens, MIN_REPLY_TOKENS),
        }
        if tools:
            kwargs["tools"] = list(tools)
        if effort is not None:
            kwargs["reasoning_effort"] = effort
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": True, "schema": dict(json_schema)},
            }
        try:
            try:
                response = self._client.chat.completions.create(**kwargs)
            except openai.RateLimitError as exc:
                if "PerDay" in exc.response.text:
                    raise
                logger.info("Gemini per-minute limit: waiting %ds", MINUTE_LIMIT_WAIT)
                self.budget.sleep(MINUTE_LIMIT_WAIT)
                self.totals.waited_seconds += MINUTE_LIMIT_WAIT
                response = self._client.chat.completions.create(**kwargs)
        except openai.RateLimitError as exc:
            raise RateLimitedError(f"Gemini: {exc}") from exc
        except openai.APIError as exc:
            if isinstance(exc, openai.APIStatusError) and exc.status_code == 413:
                raise RequestTooLargeError(str(exc)) from exc
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc
        if not response.choices:
            raise LLMError("Gemini returned no reply")
        completion = to_completion(response, f"gemini:{self.model}")
        self.totals.add(completion.usage)
        if json_schema is not None:
            _check(completion.content, json_schema)
        return completion


def _signed(message: Message) -> Message:
    """The message with a signature on its first tool call, where Gemini looks for one."""
    calls = message.get("tool_calls")
    if not calls or calls[0].get("extra_content"):
        return message
    return message | {"tool_calls": [calls[0] | {"extra_content": UNSIGNED}, *calls[1:]]}


def _check(content: str, schema: Mapping[str, Any]) -> None:
    try:
        jsonschema.validate(json.loads(content), dict(schema))
    except (json.JSONDecodeError, jsonschema.ValidationError) as exc:
        raise StructuredOutputError(f"Gemini: {str(exc)[:300]}") from exc
