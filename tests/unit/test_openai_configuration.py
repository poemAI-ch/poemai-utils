import pytest
from poemai_utils.ai_model import AIApiType
from poemai_utils.openai import (
    OPENAI_MODEL,
    OpenAIConfigurationError,
    validate_openai_configuration,
)


@pytest.mark.parametrize("model", [OPENAI_MODEL.GPT_6_LUNA, "GPT_6_LUNA", "gpt-6-luna"])
@pytest.mark.parametrize("api_type", ["chat_completions", AIApiType.CHAT_COMPLETIONS])
def test_public_preflight_accepts_model_and_endpoint_spellings(model, api_type):
    assert (
        validate_openai_configuration(
            model=model,
            api_type=api_type,
            has_function_tools=True,
            reasoning_effort="none",
        )
        is None
    )


@pytest.mark.parametrize(
    "settings", [{}, {"reasoning_effort": None}, {"reasoning_effort": "low"}]
)
def test_luna_chat_tool_error_gives_the_exact_configuration(settings):
    with pytest.raises(OpenAIConfigurationError) as error:
        validate_openai_configuration(
            model="gpt-6-luna",
            api_type="chat_completions",
            has_function_tools=True,
            **settings,
        )
    assert str(error.value) == (
        "To use gpt-6-luna on chat_completions with function tools, "
        'set reasoning_effort to the string "none".'
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": "custom-model"},
        {"model": "text-embedding-3-small"},
        {"api_type": "invalid"},
        {"api_type": AIApiType.EMBEDDINGS},
        {"has_function_tools": "false"},
        {"reasoning_effort": []},
    ],
)
def test_public_preflight_raises_configuration_error_for_invalid_inputs(overrides):
    settings = dict(model="gpt-6-luna", api_type="responses", has_function_tools=False)
    settings.update(overrides)
    with pytest.raises(OpenAIConfigurationError):
        validate_openai_configuration(**settings)
