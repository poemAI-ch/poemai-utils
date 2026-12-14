import logging
import os
import time

import pytest
from poemai_utils.openai.ask import Ask
from poemai_utils.openai.ask_responses import AskResponses
from poemai_utils.openai.openai_model import OPENAI_MODEL

_logger = logging.getLogger(__name__)

# Keep previous Astra coverage alongside the newly registered featured models.
MODEL_CASES = (
    (OPENAI_MODEL.GPT_6_ASTRA, "low", 1024),
    (OPENAI_MODEL.GPT_6_2_ASTRA, "low", 1024),
    (OPENAI_MODEL.GPT_6_3_ASTRA, "low", 1024),
    (OPENAI_MODEL.GPT_6_2_SOL, "low", 1024),
    (OPENAI_MODEL.GPT_6_1_TERRA, "none", 128),
    (OPENAI_MODEL.GPT_6_LUNA, "none", 128),
)


@pytest.fixture(scope="module")
def api_key():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("Set OPENAI_API_KEY to run GPT-6 integration tests.")
    return api_key


@pytest.mark.integration
@pytest.mark.external
@pytest.mark.parametrize(
    "model,effort,token_budget",
    MODEL_CASES,
    ids=[case[0].value for case in MODEL_CASES],
)
@pytest.mark.parametrize("endpoint", ["chat_completions", "responses"])
def test_gpt_6_models_real_api(api_key, model, effort, token_budget, endpoint):
    prompt = "Reply with exactly MODEL_OK and nothing else."
    started = time.perf_counter()
    response_id = None
    usage = None

    if endpoint == "chat_completions":
        output_text = Ask(model=model, openai_api_key=api_key).ask(
            prompt,
            max_tokens=token_budget,
            reasoning_effort=effort,
            verbosity="low",
        )
    else:
        response = AskResponses(openai_api_key=api_key, model=model).ask(
            input=prompt,
            max_output_tokens=token_budget,
            reasoning_effort=effort,
            verbosity="low",
            store=False,
        )
        output_text = getattr(response, "output_text", "")
        response_id = getattr(response, "id", None)
        usage = getattr(response, "usage", None)
        assert response.status == "completed", response

    _logger.info(
        "GPT-6 model=%s endpoint=%s duration=%.3fs response_id=%s usage=%s output=%r",
        model.model_key,
        endpoint,
        time.perf_counter() - started,
        response_id,
        usage,
        output_text,
    )
    assert (output_text or "").strip() == "MODEL_OK"
