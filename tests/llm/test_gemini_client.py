"""GeminiClient against a fake HTTP transport: real SDK, no network, no quota."""

import json
from typing import Any

import httpx2 as httpx  # what the OpenAI SDK uses
import pytest

from cryptic_agent.llm.client import (
    LLMError,
    Message,
    RateLimitedError,
    RequestTooLargeError,
    StructuredOutputError,
    TokenBudget,
)
from cryptic_agent.llm.gemini import UNSIGNED, GeminiClient

ASK: list[Message] = [{"role": "user", "content": "Senator arranged crime (7)"}]
SIGNATURE = {"google": {"thought_signature": "c2lnbmVk"}}
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def reply(message: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "1",
            "object": "chat.completion",
            "created": 0,
            "model": "gemini-test",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


def limited(quota: str) -> httpx.Response:
    details = [{"violations": [{"quotaId": f"GenerateRequests{quota}PerProjectPerModel-FreeTier"}]}]
    error = {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota", "details": details}
    return httpx.Response(429, json=[{"error": error}])


def tool_call(**extra: Any) -> dict[str, Any]:
    function = {"name": "find_anagrams", "arguments": '{"letters": "senator"}'}
    return {"id": "c1", "type": "function", "function": function} | extra


class Fake:
    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.urls: list[str] = []
        self.slept: list[float] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        self.urls.append(str(request.url))
        return self.responses.pop(0)

    def client(self) -> GeminiClient:
        return GeminiClient(
            model="gemini-test",
            api_key="test",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(self)),
            budget=TokenBudget(sleep=self.slept.append),
        )


def test_a_reply_names_its_model_and_is_counted() -> None:
    fake = Fake(reply({"role": "assistant", "content": "TREASON"}))
    client = fake.client()

    completion = client.complete(ASK, effort="medium")

    assert (completion.content, completion.model) == ("TREASON", "gemini:gemini-test")
    assert client.totals.requests == 1 and client.totals.prompt_tokens == 10
    assert fake.urls == ["https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"]
    assert fake.requests[0]["reasoning_effort"] == "medium"


def test_its_own_signature_goes_back_unchanged() -> None:
    call = tool_call(extra_content=SIGNATURE)
    fake = Fake(
        reply({"role": "assistant", "content": None, "tool_calls": [call]}),
        reply({"role": "assistant", "content": "ok"}),
    )
    client = fake.client()

    first = client.complete(ASK)
    client.complete(
        [*ASK, first.as_message(), {"role": "tool", "tool_call_id": "c1", "content": "[]"}]
    )

    assert first.tool_calls[0].arguments == {"letters": "senator"}
    assert fake.requests[1]["messages"][1]["tool_calls"][0]["extra_content"] == SIGNATURE


def test_a_call_from_another_model_gets_the_placeholder_and_is_not_changed_in_place() -> None:
    history: list[Message] = [
        *ASK,
        {"role": "assistant", "content": "", "tool_calls": [tool_call(), tool_call(id="c2")]},
    ]
    fake = Fake(reply({"role": "assistant", "content": "ok"}))

    fake.client().complete(history)

    first, second = fake.requests[0]["messages"][1]["tool_calls"]
    assert first["extra_content"] == UNSIGNED and "extra_content" not in second
    assert "extra_content" not in history[1]["tool_calls"][0]


@pytest.mark.parametrize("content", ["", "not json", '{"answer": 7}'])
def test_a_reply_that_breaks_the_schema_is_reported(content: str) -> None:
    fake = Fake(reply({"role": "assistant", "content": content}))

    with pytest.raises(StructuredOutputError):
        fake.client().complete(ASK, json_schema=SCHEMA)


def test_a_daily_limit_stops_at_once() -> None:
    fake = Fake(limited("PerDay"))

    with pytest.raises(RateLimitedError):
        fake.client().complete(ASK)

    assert fake.slept == [] and len(fake.requests) == 1


def test_a_minute_limit_is_waited_out_once() -> None:
    fake = Fake(limited("PerMinute"), reply({"role": "assistant", "content": "ok"}))
    client = fake.client()

    assert client.complete(ASK).content == "ok"
    assert fake.slept == [60] and client.totals.waited_seconds == 60


@pytest.mark.parametrize(("status", "error"), [(413, RequestTooLargeError), (500, LLMError)])
def test_other_failures_use_our_errors(status: int, error: type[LLMError]) -> None:
    fake = Fake(httpx.Response(status, json={"error": {"message": "no"}}))

    with pytest.raises(error):
        fake.client().complete(ASK)
