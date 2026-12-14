import json
from unittest.mock import MagicMock, patch

import pytest
from poemai_utils.ai_model import AIApiType
from poemai_utils.openai.ask import Ask
from poemai_utils.openai.ask_lean import AskLean
from poemai_utils.openai.ask_responses import AskResponses
from poemai_utils.openai.openai_model import (
    OPENAI_MODEL,
    model_supports_chat_completions_tools,
    prepare_openai_request,
    validate_reasoning_effort,
)

MODELS = (
    (OPENAI_MODEL.GPT_6_2_ASTRA, "low", False),
    (OPENAI_MODEL.GPT_6_3_ASTRA, "low", False),
    (OPENAI_MODEL.GPT_6_2_SOL, "low", False),
    (OPENAI_MODEL.GPT_6_1_TERRA, "none", False),
    (OPENAI_MODEL.GPT_6_LUNA, "none", True),
)
TOOLS = [{"type": "function", "function": {"name": "get_status"}}]


def successful_response():
    response = MagicMock()
    response.status_code = 200
    response.json.return_value = {
        "id": "resp_test",
        "output_text": "MODEL_OK",
        "choices": [{"message": {"content": "MODEL_OK"}}],
    }
    return response


@pytest.mark.parametrize("model,effort,chat_tools", MODELS)
def test_registration_and_capabilities(model, effort, chat_tools):
    assert OPENAI_MODEL(model.value) is model
    assert OPENAI_MODEL.by_model_key(model.calc_model_key()) is model
    assert set(model.api_types) == {AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES}
    assert model.supports_vision
    assert model.supports_reasoning
    assert model.requires_max_completion_tokens
    expected_efforts = {"low", "medium", "high", "xhigh", "max"}
    if effort == "none":
        expected_efforts.add("none")
    assert model.supported_reasoning_efforts == expected_efforts
    for allowed in expected_efforts:
        validate_reasoning_effort(model, allowed)
    with pytest.raises(ValueError):
        validate_reasoning_effort(model, "minimal")
    assert model_supports_chat_completions_tools(model, effort) is chat_tools


@pytest.mark.parametrize("model,effort,chat_tools", MODELS)
def test_chat_request_controls(model, effort, chat_tools):
    with patch("openai.OpenAI") as client_class:
        client_class.return_value.chat.completions.create.return_value.choices[
            0
        ].message.content = "MODEL_OK"
        answer = Ask(model=model, openai_api_key="test-key").ask(
            "test",
            reasoning_effort=effort,
            verbosity="low",
            max_tokens=128,
            additional_args={"reasoning_effort": "invalid", "top_p": 0.5},
        )
    request = client_class.return_value.chat.completions.create.call_args.kwargs
    assert answer == "MODEL_OK"
    assert request["model"] == model.model_key
    assert request["max_completion_tokens"] == 128
    assert "max_tokens" not in request
    assert request["reasoning_effort"] == effort
    assert request["verbosity"] == "low"
    assert ("temperature" in request) == (effort == "none")
    assert ("top_p" in request) == (effort == "none")


@pytest.mark.parametrize("model,effort,chat_tools", MODELS)
def test_lean_and_responses_controls(model, effort, chat_tools):
    with patch(
        "poemai_utils.openai.ask_lean.requests.post", return_value=successful_response()
    ) as post:
        AskLean(openai_api_key="test-key", model=model).ask(
            messages=[{"role": "user", "content": "test"}],
            reasoning_effort=effort,
            verbosity="low",
            max_tokens=128,
        )
    request = json.loads(post.call_args.kwargs["data"])
    assert request["model"] == model.model_key
    assert request["max_completion_tokens"] == 128
    assert request["reasoning_effort"] == effort
    assert ("temperature" in request) == (effort == "none")

    with patch(
        "poemai_utils.openai.ask_responses.requests.post",
        return_value=successful_response(),
    ) as post:
        AskResponses(openai_api_key="test-key", model=model).ask(
            input="test",
            max_output_tokens=128,
            reasoning_effort=effort,
            reasoning={"effort": "invalid", "summary": "auto"},
            additional_args={"reasoning": {"effort": "invalid", "summary": "auto"}},
            verbosity="low",
            tools=[{"type": "function", "name": "get_status"}],
            store=False,
        )
    request = json.loads(post.call_args.kwargs["data"])
    assert request["model"] == model.model_key
    assert request["max_output_tokens"] == 128
    assert request["reasoning"] == {"effort": effort, "summary": "auto"}
    assert request["text"]["verbosity"] == "low"
    assert request["tools"][0]["name"] == "get_status"
    assert request["store"] is False
    assert ("temperature" in request) == (effort == "none")


@pytest.mark.parametrize("model", [case[0] for case in MODELS])
@pytest.mark.parametrize("api_type", [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES])
def test_sampling_controls_follow_final_effort(model, api_type):
    for effort in (None, "low", "none"):
        if effort == "none" and effort not in model.supported_reasoning_efforts:
            continue
        controls = {
            "temperature": 0.4,
            "top_p": 0.5,
            "logprobs": True,
            "top_logprobs": 2,
        }
        request = dict(controls)
        if api_type == AIApiType.RESPONSES:
            request.update(
                reasoning={"effort": effort},
                include=["message.output_text.logprobs", "reasoning.encrypted_content"],
            )
        else:
            request["reasoning_effort"] = effort
        prepared = prepare_openai_request(model, api_type, request)
        for parameter in controls:
            assert (parameter in prepared) == (effort == "none")
        if api_type == AIApiType.RESPONSES:
            assert ("message.output_text.logprobs" in prepared["include"]) == (
                effort == "none"
            )
            assert "reasoning.encrypted_content" in prepared["include"]
        assert all(parameter in request for parameter in controls)


@pytest.mark.parametrize("wrapper", ["chat", "lean", "responses"])
@pytest.mark.parametrize("effort", ["none", "minimal"])
def test_overrides_cannot_bypass_reasoning_validation(wrapper, effort):
    model = OPENAI_MODEL.GPT_6_2_ASTRA
    with patch("openai.OpenAI"), patch("requests.post") as post:
        with pytest.raises(ValueError, match="reasoning_effort"):
            if wrapper == "chat":
                Ask(model=model, openai_api_key="test-key").ask(
                    "test", additional_args={"reasoning_effort": effort}
                )
            elif wrapper == "lean":
                AskLean(model=model, openai_api_key="test-key").ask(
                    messages=[], additional_args={"reasoning_effort": effort}
                )
            else:
                AskResponses(model=model, openai_api_key="test-key").ask(
                    input="test", additional_args={"reasoning": {"effort": effort}}
                )
        post.assert_not_called()


@pytest.mark.parametrize("model,effort,chat_tools", MODELS)
@pytest.mark.parametrize("wrapper", ["chat", "lean"])
def test_chat_tool_restrictions_after_overrides(model, effort, chat_tools, wrapper):
    with (
        patch("openai.OpenAI") as client_class,
        patch("requests.post", return_value=successful_response()) as post,
    ):
        if wrapper == "chat":
            call = lambda: Ask(model=model, openai_api_key="test-key").ask(
                "test",
                additional_args={"tools": TOOLS, "reasoning_effort": "high"},
                reasoning_effort=effort,
            )
        else:
            call = lambda: AskLean(model=model, openai_api_key="test-key").ask(
                messages=[],
                additional_args={"tools": TOOLS, "reasoning_effort": "high"},
                reasoning_effort=effort,
            )
        if chat_tools:
            call()
        else:
            with pytest.raises(ValueError, match="with function tools"):
                call()
            post.assert_not_called()
            client_class.return_value.chat.completions.create.assert_not_called()


@pytest.mark.parametrize("effort", [None, "low", "medium", "high", "xhigh", "max"])
def test_luna_chat_tools_require_explicit_none(effort):
    assert not model_supports_chat_completions_tools(OPENAI_MODEL.GPT_6_LUNA, effort)
    with pytest.raises(ValueError, match="with function tools"):
        prepare_openai_request(
            OPENAI_MODEL.GPT_6_LUNA,
            AIApiType.CHAT_COMPLETIONS,
            {"tools": TOOLS, "reasoning_effort": effort},
        )


def test_unknown_models_keep_passthrough_behavior():
    request = {"temperature": 0.5, "tools": TOOLS, "reasoning_effort": "custom-effort"}
    assert (
        prepare_openai_request("custom-model", AIApiType.CHAT_COMPLETIONS, request)
        == request
    )


@pytest.mark.parametrize(
    "model,effort,allowed",
    [
        (OPENAI_MODEL.GPT_5_4, None, True),
        (OPENAI_MODEL.GPT_5_4, "low", False),
        (OPENAI_MODEL.GPT_5_6, None, False),
        (OPENAI_MODEL.GPT_5_6, "none", True),
        (OPENAI_MODEL.GPT_6_LUNA, "none", True),
        (OPENAI_MODEL.GPT_5_2025_08_07, "minimal", True),
        (OPENAI_MODEL.GPT_5_2025_08_07, "xhigh", False),
    ],
)
def test_chat_function_tools_use_final_effort(model, effort, allowed):
    with patch("openai.OpenAI") as client:
        ask = Ask(model=model, openai_api_key="test-key")
        create = client.return_value.chat.completions.create
        controls = {"tools": TOOLS}
        if effort is not None:
            controls["reasoning_effort"] = effort
        if allowed:
            ask.ask_chat("test", additional_args=controls)
            create.assert_called_once()
        else:
            with pytest.raises(ValueError, match="with function tools"):
                ask.ask_chat("test", additional_args=controls)
            create.assert_not_called()


@pytest.mark.asyncio
async def test_async_chat_rejects_max_before_opening_transport():
    from poemai_utils.openai.ask import AsyncOpenai

    ask = AsyncOpenai(model=OPENAI_MODEL.GPT_6_LUNA, openai_api_key="test-key")
    with patch.object(ask.httpx, "AsyncClient") as client:
        with pytest.raises(ValueError, match="chat_completions.*reasoning_effort"):
            await anext(ask.ask_chat_async(messages=[], reasoning_effort="max"))
        client.assert_not_called()


def test_responses_validates_final_model_after_override():
    with patch("requests.post", return_value=successful_response()) as post:
        ask = AskResponses(model=OPENAI_MODEL.GPT_4_1, openai_api_key="test-key")
        ask.ask(
            "test", additional_args={"model": "gpt-6-luna"}, reasoning={"effort": "max"}
        )
        assert json.loads(post.call_args.kwargs["data"])["reasoning"]["effort"] == "max"
        post.reset_mock()
        with pytest.raises(ValueError, match="gpt-5.4 on responses"):
            ask.ask(
                "test", reasoning_effort="max", additional_args={"model": "gpt-5.4"}
            )
        post.assert_not_called()
