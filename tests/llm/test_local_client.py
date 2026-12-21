"""LocalClient tests use a fake HTTP transport: no Ollama, no network."""

import json
from typing import Any

import httpx
import pytest

from cryptic_agent.llm.client import (
    InvalidToolCallError,
    LLMError,
    LocalClient,
    StructuredOutputError,
    ToolCall,
    Usage,
)


def reply(message: dict[str, Any], **usage: Any) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, **usage},
        },
    )


def make_client(response: httpx.Response | Exception) -> tuple[LocalClient, list[Any]]:
    sent: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append((request.url.path, json.loads(request.content)))
        if isinstance(response, Exception):
            raise response
        return response

    client = LocalClient(http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return client, sent


def ask(client: LocalClient, **kwargs: Any) -> Any:
    return client.complete([{"role": "user", "content": "hi"}], **kwargs)


def test_plain_reply_usage_and_request_shape() -> None:
    client, sent = make_client(reply({"role": "assistant", "content": "hello"}))

    out = ask(client)

    assert out.content == "hello" and out.finish_reason == "stop"
    assert out.usage == Usage(prompt_tokens=10, completion_tokens=5)
    assert client.totals.requests == 1
    path, body = sent[0]
    assert path == "/v1/chat/completions"
    assert body["model"] == "qwen3.5:4b-q4_K_M"


def test_reasoning_is_kept_apart_from_the_answer() -> None:
    client, _ = make_client(
        reply(
            {"role": "assistant", "content": "SENATOR", "reasoning": "an anagram"},
            completion_tokens_details={"reasoning_tokens": 3},
        )
    )

    out = ask(client)

    assert out.reasoning == "an anagram" and out.usage.reasoning_tokens == 3


def test_tool_call_is_parsed_and_tools_are_sent() -> None:
    call = {"id": "c1", "function": {"name": "anagram", "arguments": '{"letters": "abc"}'}}
    client, sent = make_client(reply({"content": "", "tool_calls": [call]}))
    tools = [{"type": "function", "function": {"name": "anagram"}}]

    out = ask(client, tools=tools)

    assert out.tool_calls == [ToolCall("c1", "anagram", {"letters": "abc"})]
    assert sent[0][1]["tools"] == tools


def test_json_schema_is_sent_strict_and_the_reply_checked() -> None:
    client, sent = make_client(reply({"content": '{"answer": "X"}'}))

    out = ask(client, json_schema={"type": "object"})

    assert json.loads(out.content) == {"answer": "X"}
    assert sent[0][1]["response_format"]["json_schema"]["strict"] is True


def test_non_json_reply_to_a_schema_request_is_a_structured_output_error() -> None:
    client, _ = make_client(reply({"content": "not json"}))

    with pytest.raises(StructuredOutputError):
        ask(client, json_schema={"type": "object"})


def test_malformed_tool_arguments_are_an_invalid_tool_call() -> None:
    call = {"id": "c1", "function": {"name": "anagram", "arguments": "{oops"}}
    client, _ = make_client(reply({"content": "", "tool_calls": [call]}))

    with pytest.raises(InvalidToolCallError):
        ask(client)


def test_connection_refused_says_how_to_start_ollama() -> None:
    client, _ = make_client(httpx.ConnectError("refused"))

    with pytest.raises(LLMError, match=r"infra/ollama-serve\.sh"):
        ask(client)


def test_http_error_status_is_an_llm_error() -> None:
    client, _ = make_client(httpx.Response(404, text="model not found"))

    with pytest.raises(LLMError, match="404"):
        ask(client)
