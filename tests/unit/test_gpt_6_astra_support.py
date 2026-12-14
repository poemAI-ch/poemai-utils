import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from poemai_utils.ai_model import AIApiType
from poemai_utils.openai.ask import Ask
from poemai_utils.openai.ask_lean import AskLean
from poemai_utils.openai.ask_responses import AskResponses
from poemai_utils.openai.openai_model import (
    GPT_6_ASTRA_REASONING_EFFORTS,
    OPENAI_MODEL,
    validate_reasoning_effort,
)

ASTRA = OPENAI_MODEL.GPT_6_ASTRA


def _successful_responses_response():
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {
        "id": "resp_astra",
        "model": ASTRA.model_key,
        "output_text": "ASTRA_OK",
    }
    return response


def test_gpt_6_astra_is_registered_with_documented_capabilities():
    assert OPENAI_MODEL(ASTRA.model_key) is ASTRA
    assert OPENAI_MODEL.by_model_key(ASTRA.model_key) is ASTRA
    assert OPENAI_MODEL.by_model_key(ASTRA.calc_model_key()) is ASTRA
    assert set(ASTRA.api_types) == {
        AIApiType.CHAT_COMPLETIONS,
        AIApiType.RESPONSES,
    }
    assert ASTRA.supports_vision is True
    assert ASTRA.supports_reasoning is True
    assert ASTRA.supports_temperature is False
    assert ASTRA.requires_max_completion_tokens is True
    assert ASTRA.supported_reasoning_efforts == GPT_6_ASTRA_REASONING_EFFORTS
    assert ASTRA.supports_chat_completions_tools is False


def test_gpt_6_astra_chat_completions_forwards_supported_controls():
    with patch("openai.OpenAI") as openai_class:
        client = MagicMock()
        openai_class.return_value = client
        client.chat.completions.create.return_value.choices[0].message.content = (
            "ASTRA_OK"
        )

        answer = Ask(model=ASTRA, openai_api_key="test-key").ask(
            "Reply with ASTRA_OK.", reasoning_effort="low", verbosity="low"
        )

    assert answer == "ASTRA_OK"
    request = client.chat.completions.create.call_args.kwargs
    assert request["model"] == ASTRA.model_key
    assert request["reasoning_effort"] == "low"
    assert request["verbosity"] == "low"
    assert request["max_completion_tokens"] == 600
    assert "temperature" not in request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        ASTRA,
        OPENAI_MODEL.GPT_6_2_ASTRA,
        OPENAI_MODEL.GPT_6_3_ASTRA,
        OPENAI_MODEL.GPT_6_2_SOL,
        OPENAI_MODEL.GPT_6_1_TERRA,
        OPENAI_MODEL.GPT_6_LUNA,
    ],
)
async def test_gpt_6_async_chat_omits_temperature_and_uses_completion_tokens(model):
    async_client = MagicMock()
    async_client.__aenter__.return_value = async_client
    async_client.__aexit__.return_value = None
    response = AsyncMock()
    response.__aenter__.return_value = response
    response.__aexit__.return_value = None
    response.status_code = 200

    async def aiter_text():
        yield 'data: {"choices": [{"delta": {"content": "ASTRA_OK"}}]}\n\n'

    response.aiter_text = aiter_text
    async_client.stream.return_value = response
    httpx_mock = MagicMock()
    httpx_mock.AsyncClient.return_value = async_client

    with patch("openai.OpenAI"):
        ask = Ask(model=model, openai_api_key="test-key")
    ask.async_openai.httpx = httpx_mock

    chunks = [
        chunk
        async for chunk in ask.ask_async("Reply with ASTRA_OK.", reasoning_effort="low")
    ]

    assert chunks == [{"content": "ASTRA_OK"}]
    request = json.loads(async_client.stream.call_args.kwargs["content"])
    assert request["model"] == model.model_key
    assert request["reasoning_effort"] == "low"
    assert request["max_completion_tokens"] == 600
    assert "max_tokens" not in request
    assert "temperature" not in request


def test_gpt_6_astra_responses_forwards_tools_and_supported_controls():
    with patch(
        "poemai_utils.openai.ask_responses.requests.post",
        return_value=_successful_responses_response(),
    ) as post:
        AskResponses(openai_api_key="test-key", model=ASTRA).ask(
            input="Reply with ASTRA_OK.",
            reasoning_effort="low",
            tools=[
                {
                    "type": "function",
                    "name": "get_status",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        )

    request = json.loads(post.call_args.kwargs["data"])
    assert request["model"] == ASTRA
    assert request["reasoning"] == {"effort": "low"}
    assert request["tools"][0]["name"] == "get_status"
    assert "temperature" not in request


def test_gpt_6_astra_lean_chat_uses_completion_tokens_without_temperature():
    with patch(
        "poemai_utils.openai.ask_lean.requests.post",
        return_value=_successful_responses_response(),
    ) as post:
        AskLean(openai_api_key="test-key", model=ASTRA).ask(
            messages=[{"role": "user", "content": "Reply with ASTRA_OK."}],
            reasoning_effort="low",
        )

    request = json.loads(post.call_args.kwargs["data"])
    assert request["model"] == ASTRA
    assert request["reasoning_effort"] == "low"
    assert request["max_completion_tokens"] == 600
    assert "max_tokens" not in request
    assert "temperature" not in request


@pytest.mark.parametrize(
    "call",
    [
        lambda: Ask(model=ASTRA, openai_api_key="test-key").ask(
            "test", reasoning_effort="none"
        ),
        lambda: AskResponses(openai_api_key="test-key", model=ASTRA).ask(
            input="test", reasoning={"effort": "none"}
        ),
        lambda: AskLean(openai_api_key="test-key", model=ASTRA).ask(
            messages=[{"role": "user", "content": "test"}], reasoning_effort="none"
        ),
    ],
)
def test_gpt_6_astra_rejects_none_reasoning_effort(call):
    with pytest.raises(ValueError, match="low"):
        call()


def test_gpt_6_astra_chat_completions_rejects_typed_tools():
    with pytest.raises(ValueError, match="with function tools"):
        AskLean(openai_api_key="test-key", model=ASTRA).ask(
            messages=[{"role": "user", "content": "test"}],
            tools=[{"type": "function", "function": {"name": "get_status"}}],
        )


def test_gpt_5_6_retains_none_reasoning_effort():
    validate_reasoning_effort(OPENAI_MODEL.GPT_5_6_SOL, "none")
