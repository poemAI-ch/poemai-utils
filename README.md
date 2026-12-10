# poemai-utils

This package is a collection of utilities for AI projects.

## Validate an OpenAI configuration

Call `validate_openai_configuration` with the settings your application will
send. It checks the local model catalog without credentials or a network call.
A valid configuration returns `None`. An invalid combination raises
`OpenAIConfigurationError`, a subclass of `ValueError`.

```python
from poemai_utils.openai import validate_openai_configuration

validate_openai_configuration(
    model="GPT_6_LUNA",
    api_type="chat_completions",
    has_function_tools=True,
    reasoning_effort="none",
)
```

Use Python `None` or leave out `reasoning_effort` to select the model default.
Use the string `"none"` to explicitly disable reasoning. For Luna with Chat
Completions and function tools, use `"none"`.

The model can be an `OPENAI_MODEL` member, its enum name, or its wire ID
(such as `"gpt-6-luna"`). The endpoint accepts `"chat_completions"`,
`"responses"`, or the corresponding `AIApiType` member. Set
`has_function_tools=True` when the effective tool list contains a function tool.

## Text-to-speech

The audio API resolves a recommended OpenAI model and MP3 output format by
default, while still accepting enum values or raw model keys:

```python
from poemai_utils.audio import (
    DEFAULT_OPENAI_SPEECH_MODEL,
    OpenAITextToSpeech,
    SpeechOutputFormat,
    TextToSpeechRequest,
)

request = TextToSpeechRequest(
    "Welcome to the workshop.",
    model=DEFAULT_OPENAI_SPEECH_MODEL,
    output_format=SpeechOutputFormat.WAV,
)
request = TextToSpeechRequest("A preview.", model="future-openai-tts-model")
result = OpenAITextToSpeech(api_key="...").synthesize(request)

print(result.audio_bytes, result.content_type, result.file_extension)
print(result.provider_request_id)
```

Pass an API key explicitly when constructing the adapter; otherwise the OpenAI
SDK uses its normal environment configuration. Synthesis errors expose a
stable `code` and `retryable` flag.
