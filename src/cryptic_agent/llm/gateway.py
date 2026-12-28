"""One LLMClient over several free ones: use the first until its quota runs out, then the next.

A provider that runs out rests for REST_SECONDS before it is tried again, because free
quotas come back during the day. A request too large for one provider goes to the next
for that request only. Any other error is the caller's to handle, as with a single client.

A conversation can move between providers part-way: messages are kept in the shared
OpenAI shape, and each client adjusts them for its own API.
"""

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from cryptic_agent import config
from cryptic_agent.llm.client import (
    Completion,
    Effort,
    GroqClient,
    LLMClient,
    Message,
    RateLimitedError,
    RequestTooLargeError,
    UsageTotals,
)
from cryptic_agent.llm.gemini import GeminiClient

logger = logging.getLogger(__name__)

REST_SECONDS = 15 * 60


@dataclass
class ModelGateway:
    clients: Sequence[tuple[str, LLMClient]]  # in order of preference, each with its name
    totals: UsageTotals = field(default_factory=UsageTotals)  # shared with the clients
    clock: Callable[[], float] = time.monotonic
    _back_at: dict[str, float] = field(default_factory=dict)

    def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        json_schema: Mapping[str, Any] | None = None,
        max_tokens: int = 4096,
        effort: Effort | None = None,
    ) -> Completion:
        too_large: RequestTooLargeError | None = None
        limited: RateLimitedError | None = None
        for name, client in self.clients:
            if self.clock() < self._back_at.get(name, float("-inf")):
                continue
            try:
                return client.complete(
                    messages,
                    tools=tools,
                    json_schema=json_schema,
                    max_tokens=max_tokens,
                    effort=effort,
                )
            except RateLimitedError as exc:
                logger.warning("%s is out of quota, trying the next model", name)
                self._back_at[name] = self.clock() + REST_SECONDS
                limited = exc
            except RequestTooLargeError as exc:
                logger.info("request too large for %s, trying the next model", name)
                too_large = exc
        if too_large:  # the caller can shorten it, and that provider still has quota
            raise too_large
        names = ", ".join(name for name, _ in self.clients)
        raise RateLimitedError(f"every model is out of quota ({names}): {limited or 'resting'}")


def make_gateway() -> ModelGateway:
    """The models in config.models() whose API key is set."""
    totals = UsageTotals()
    clients: list[tuple[str, LLMClient]] = []
    missing: list[str] = []
    for provider, model in config.models():
        key_name = config.KEY_ENV_VARS[provider]
        try:
            key = config.get_api_key(key_name)
        except config.MissingAPIKeyError:
            missing.append(key_name)
            continue
        client: LLMClient = (
            GroqClient(model=model, api_key=key, totals=totals)
            if provider == "groq"
            else GeminiClient(model=model, api_key=key, totals=totals)
        )
        clients.append((f"{provider}:{model}", client))
    if not clients:
        raise config.MissingAPIKeyError(
            f"{' or '.join(dict.fromkeys(missing))} is not set. Add one to your environment or "
            "to a .env file (see .env.example)."
        )
    return ModelGateway(clients, totals=totals)
