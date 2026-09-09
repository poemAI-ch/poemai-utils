import logging
import os
import time

import pytest
from poemai_utils.openai.ask import Ask
from poemai_utils.openai.ask_responses import AskResponses
from poemai_utils.openai.openai_model import OPENAI_MODEL

_logger = logging.getLogger(__name__)


@pytest.fixture(scope="module")
def api_key():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("Set OPENAI_API_KEY to run GPT-6 Astra integration tests.")
    return api_key


@pytest.mark.integration
@pytest.mark.external
def test_gpt_6_astra_real_api(api_key):
    model = OPENAI_MODEL.GPT_6_ASTRA
    prompt = "Reply with exactly ASTRA_OK and nothing else."

    chat_started = time.perf_counter()
    chat_response = Ask(model=model, openai_api_key=api_key).ask(
        prompt,
        max_tokens=32,
        reasoning_effort="low",
        verbosity="low",
    )
    _logger.info(
        "GPT-6 Astra Chat Completions duration=%.3fs output=%r",
        time.perf_counter() - chat_started,
        chat_response,
    )
    assert "ASTRA_OK" in (chat_response or "")

    responses_started = time.perf_counter()
    responses_response = AskResponses(openai_api_key=api_key, model=model).ask(
        input=prompt,
        max_output_tokens=32,
        reasoning_effort="low",
        verbosity="low",
        store=False,
    )
    output_text = getattr(responses_response, "output_text", "")
    _logger.info(
        "GPT-6 Astra Responses duration=%.3fs response_id=%s output=%r",
        time.perf_counter() - responses_started,
        getattr(responses_response, "id", None),
        output_text,
    )
    assert "ASTRA_OK" in output_text
