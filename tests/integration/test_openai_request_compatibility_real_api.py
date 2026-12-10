r"""Opt-in compatibility matrix for the synchronous OpenAI wrappers.

From the checkout root, use for example:

    OPENAI_LIVE_MATRIX=1 PYTHONPATH=src python -m pytest -q \
        tests/integration/test_openai_request_compatibility_real_api.py \
        -k 'GPT_6_LUNA and text-only and (effort-omitted or effort-none-string or effort-low)' \
        -o junit_family=xunit1 --junitxml=/tmp/openai-luna.xml

Remove the -k expression to run the full matrix. Use text-only or with-image
and the enum name in -k to select subsets. --collect-only needs no credentials.
"""

import json
import os
from dataclasses import dataclass, field

import httpx
import openai
import pytest
import requests
from poemai_utils.ai_model import AIApiType
from poemai_utils.openai import OpenAIConfigurationError
from poemai_utils.openai.ask import Ask
from poemai_utils.openai.ask_responses import AskResponses
from poemai_utils.openai.openai_model import OPENAI_MODEL, OPENAI_REASONING_EFFORTS

pytestmark = [pytest.mark.integration, pytest.mark.external]

CHAT = "chat_completions"
RESPONSES = "responses"
API_BASE = "https://api.openai.com/v1"
MODELS = [
    model
    for model in OPENAI_MODEL
    if set(model.api_types) & {AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES}
]
EFFORTS = [
    None,
    "none",
    *sorted(OPENAI_REASONING_EFFORTS - {"none"}),
]
PROMPT = "Reply with OK."
OUTPUT_TOKEN_LIMIT = 256
FUNCTION_TOOL = {
    "type": "function",
    "function": {
        "name": "get_status",
        "description": "Return a fixed status.",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
}
# Solid red 32 x 32 PNG. No external image hosting or fixture dependency.
IMAGE_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKElEQVR4nO3NsQ0AAAzC"
    "MP5/un0CNkuZ41wybXsHAAAAAAAAAAAAxR4yw/wuPL6QkAAAAABJRU5ErkJggg=="
)


@pytest.fixture(scope="module")
def api_key():
    if os.getenv("OPENAI_LIVE_MATRIX") != "1":
        pytest.skip("Set OPENAI_LIVE_MATRIX=1 to opt into the OpenAI request matrix.")
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        pytest.skip("Set OPENAI_API_KEY to run the OpenAI request matrix.")
    return key


@dataclass
class Exchange:
    payload: dict = field(default_factory=dict)
    status: int | None = None
    request_id: str | None = None
    error: dict = field(default_factory=dict)

    def observe_response(self, response):
        self.status = response.status_code
        self.request_id = response.headers.get("x-request-id")
        if self.status >= 400:
            try:
                error = response.json().get("error", {})
            except (ValueError, AttributeError):
                return
            if isinstance(error, dict):
                self.error = error


@pytest.fixture
def exchange(monkeypatch, endpoint):
    """Observe the serialized request and forward it using the normal transport."""
    result = Exchange()
    if endpoint == CHAT:
        send = httpx.Client.send

        def observe_chat(client, request, **kwargs):
            result.payload = json.loads(request.read())
            response = send(client, request, **kwargs)
            if response.status_code >= 400:
                response.read()
            result.observe_response(response)
            return response

        monkeypatch.setattr(httpx.Client, "send", observe_chat)
    else:
        send = requests.Session.send

        def observe_responses(session, request, **kwargs):
            result.payload = json.loads(request.body)
            response = send(session, request, **kwargs)
            result.observe_response(response)
            return response

        monkeypatch.setattr(requests.Session, "send", observe_responses)
    return result


def ask_openai(api_key, model, endpoint, effort, tools, image):
    tool_list = [FUNCTION_TOOL] if tools else None
    if endpoint == CHAT:
        messages = None
        if image:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {"type": "image_url", "image_url": {"url": IMAGE_URL}},
                    ],
                }
            ]
        ask = Ask(model=model, openai_api_key=api_key, base_url=API_BASE)
        with ask.client.with_options(max_retries=0, timeout=60) as client:
            ask.client = client
            ask.ask_chat(
                prompt=None if image else PROMPT,
                messages=messages,
                temperature=None,
                max_tokens=OUTPUT_TOKEN_LIMIT,
                reasoning_effort=effort,
                additional_args={"tools": tool_list} if tools else None,
            )
    else:
        api_input = PROMPT
        if image:
            api_input = [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": PROMPT},
                        {"type": "input_image", "image_url": IMAGE_URL},
                    ],
                }
            ]
        AskResponses(api_key, model=model.model_key, max_retries=1).ask(
            input=api_input,
            temperature=None,
            max_output_tokens=OUTPUT_TOKEN_LIMIT,
            reasoning_effort=effort,
            tools=tool_list,
            store=False,
        )


def transmitted_controls(payload, endpoint):
    if not payload:
        return {}
    if endpoint == CHAT:
        effort = payload.get("reasoning_effort", "omitted")
        messages = payload["messages"]
        image_type = "image_url"
    else:
        effort = (payload.get("reasoning") or {}).get("effort", "omitted")
        messages = payload["input"]
        image_type = "input_image"
    image = isinstance(messages, list) and any(
        part.get("type") == image_type
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
    )
    return {"effort": effort, "tools": bool(payload.get("tools")), "image": image}


def local_compatibility_reason(error):
    if isinstance(error, OpenAIConfigurationError):
        return str(error)
    if not isinstance(error, ValueError):
        return None
    message = str(error)
    if message.startswith("reasoning_effort must be one of "):
        return message
    if message.startswith("Model "):
        for restriction in (
            "does not support chat completions",
            "does not support tool calling through Chat Completions",
        ):
            if f" {restriction}" in message:
                return message[message.index(f" {restriction}") + 1 :]
    return None


def http_outcome(status, code):
    if status == 400:
        return "openai_bad_request"
    if status == 401:
        return "authentication"
    if status in (403, 404) or code == "model_not_found":
        return "model_or_endpoint_access"
    if status == 429:
        return "rate_limit_or_quota"
    if status >= 500:
        return "openai_server_error"
    return "unexpected_http_status"


# These models accepted minimal on both endpoints in direct OpenAI probes.
# Keep coverage independent of the capability metadata being tested.
MINIMAL_MODELS = {
    OPENAI_MODEL.GPT_5,
    OPENAI_MODEL.GPT_5_MINI,
    OPENAI_MODEL.GPT_5_NANO,
    OPENAI_MODEL.GPT_5_2025_08_07,
    OPENAI_MODEL.GPT_5_MINI_2025_08_07,
    OPENAI_MODEL.GPT_5_NANO_2025_08_07,
}


def model_request_cases():
    for model in MODELS:
        efforts = list(EFFORTS)
        if model in MINIMAL_MODELS:
            efforts.append("minimal")
        for effort in efforts:
            label = {None: "omitted", "none": "none-string"}.get(effort, effort)
            for endpoint in (CHAT, RESPONSES):
                yield pytest.param(
                    model,
                    effort,
                    endpoint,
                    id=f"effort-{label}-{endpoint}-{model.name}",
                )


@pytest.mark.parametrize("model,effort,endpoint", model_request_cases())
@pytest.mark.parametrize("tools", [False, True], ids=["no-tools", "with-tools"])
@pytest.mark.parametrize("image", [False, True], ids=["text-only", "with-image"])
def test_openai_request_compatibility(
    api_key, exchange, record_property, model, endpoint, effort, tools, image
):
    requested = {
        "effort": "omitted" if effort is None else effort,
        "tools": tools,
        "image": image,
    }
    error = None
    try:
        ask_openai(api_key, model, endpoint, effort, tools, image)
    except Exception as exc:
        error = exc

    sent = transmitted_controls(exchange.payload, endpoint)
    details = (
        f"model={model.model_key} endpoint={endpoint} requested={requested!r} "
        f"sent={sent or 'no request'} status={exchange.status} "
        f"request_id={exchange.request_id}"
    )
    if exchange.status is not None and exchange.status >= 400:
        code = exchange.error.get("code")
        outcome = http_outcome(exchange.status, code)
        details += (
            f" provider_code={code!r} provider_param={exchange.error.get('param')!r}"
            f" provider_message={exchange.error.get('message')!r}"
        )
    elif error is not None:
        reason = local_compatibility_reason(error) if not sent else None
        if reason is not None:
            outcome = "blocked_locally"
        elif isinstance(
            error, (openai.APIConnectionError, requests.exceptions.RequestException)
        ) or (sent and exchange.status is None and endpoint == RESPONSES):
            outcome = "transport_error"
        else:
            outcome = "unexpected_local_error"
        details += f" error={type(error).__name__}: {reason or error}"
    elif exchange.status == 200:
        differences = [name for name in requested if requested[name] != sent[name]]
        outcome = "accepted_after_omission" if differences else "accepted"
        if differences:
            details += f" changed_controls={', '.join(differences)}"
    else:
        outcome = "unexpected_http_status"

    details = details.replace(api_key, "<redacted>")
    record_property("outcome", outcome)
    record_property("details", details)
    if outcome in {"blocked_locally", "accepted_after_omission"}:
        pytest.skip(f"{outcome}: {details}")
    if outcome != "accepted":
        pytest.fail(f"{outcome}: {details}", pytrace=False)
