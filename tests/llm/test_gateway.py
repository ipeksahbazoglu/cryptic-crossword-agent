"""Which model answers, and what happens when one runs out."""

import pytest

from cryptic_agent import config
from cryptic_agent.llm.client import (
    Completion,
    LLMError,
    Message,
    RateLimitedError,
    RequestTooLargeError,
    ScriptedLLM,
    Usage,
)
from cryptic_agent.llm.gateway import REST_SECONDS, ModelGateway, make_gateway

ASK: list[Message] = [{"role": "user", "content": "hello"}]


def says(text: str) -> Completion:
    return Completion(text, [], "stop", Usage(1, 1))


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def gateway(first: ScriptedLLM, second: ScriptedLLM) -> tuple[ModelGateway, Clock]:
    clock = Clock()
    return ModelGateway([("first", first), ("second", second)], clock=clock), clock


def test_the_second_model_is_kept_for_when_the_first_runs_out() -> None:
    first = ScriptedLLM([says("a"), RateLimitedError("per day"), says("b")])
    second = ScriptedLLM([says("x"), says("y")])
    models, clock = gateway(first, second)

    assert [models.complete(ASK).content for _ in range(3)] == ["a", "x", "y"]
    assert len(first.requests) == 2  # not asked again while it rests

    clock.now = REST_SECONDS
    assert models.complete(ASK).content == "b"


def test_the_whole_request_reaches_the_next_model() -> None:
    second = ScriptedLLM([says("x")])
    models, _ = gateway(ScriptedLLM([RateLimitedError("out")]), second)

    models.complete(ASK, tools=[{"a": 1}], json_schema={"b": 2}, max_tokens=7, effort="low")

    assert second.requests == [
        {
            "messages": ASK,
            "tools": [{"a": 1}],
            "json_schema": {"b": 2},
            "max_tokens": 7,
            "effort": "low",
        }
    ]


def test_out_of_quota_only_when_every_model_is() -> None:
    first, second = (ScriptedLLM([RateLimitedError("out")]) for _ in range(2))
    models, _ = gateway(first, second)

    for _ in range(2):  # at first, and while both rest
        with pytest.raises(RateLimitedError, match="first, second"):
            models.complete(ASK)

    assert len(first.requests) == len(second.requests) == 1


def test_a_request_too_large_for_one_does_not_rest_it() -> None:
    first = ScriptedLLM([RequestTooLargeError("413"), says("small")])
    models, _ = gateway(first, ScriptedLLM([says("big")]))

    assert models.complete(ASK).content == "big"
    assert models.complete(ASK).content == "small"


def test_too_large_is_reported_when_nothing_else_can_take_it() -> None:
    models, _ = gateway(
        ScriptedLLM([RequestTooLargeError("413")]), ScriptedLLM([RateLimitedError("out")])
    )

    with pytest.raises(RequestTooLargeError):
        models.complete(ASK)


def test_other_errors_are_not_hidden_by_the_next_model() -> None:
    second = ScriptedLLM([says("x")])
    models, _ = gateway(ScriptedLLM([LLMError("bad request")]), second)

    with pytest.raises(LLMError, match="bad request"):
        models.complete(ASK)
    assert second.requests == []


@pytest.fixture
def no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (*config.KEY_ENV_VARS.values(), config.MODELS_ENV_VAR):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.usefixtures("no_keys")
def test_only_models_with_a_key_are_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(config.API_KEY_ENV_VAR, "g")
    assert [name for name, _ in make_gateway().clients] == [f"groq:{config.MODEL}"]

    monkeypatch.setenv(config.GEMINI_KEY_ENV_VAR, "k")
    assert [name for name, _ in make_gateway().clients] == [
        f"groq:{config.MODEL}",
        f"gemini:{config.GEMINI_MODEL}",
    ]

    monkeypatch.setenv(config.MODELS_ENV_VAR, "gemini:other")
    models = make_gateway()
    assert [name for name, _ in models.clients] == ["gemini:other"]
    assert models.clients[0][1].totals is models.totals  # type: ignore[attr-defined]


@pytest.mark.usefixtures("no_keys")
def test_no_key_at_all_names_both() -> None:
    with pytest.raises(config.MissingAPIKeyError, match="GROQ_API_KEY or GEMINI_API_KEY"):
        make_gateway()


@pytest.mark.parametrize("text", ["gpt", "claude:opus", "groq:", ","])
def test_a_bad_models_setting_is_explained(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    monkeypatch.setenv(config.MODELS_ENV_VAR, text)

    with pytest.raises(config.ModelsSettingError, match="provider:model"):
        config.models()
