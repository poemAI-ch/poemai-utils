from enum import Enum

from poemai_utils.ai_model import AIApiType, AIModel
from poemai_utils.enum_utils import add_enum_attrs, add_enum_repr_attr

OPENAI_REASONING_EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})
REASONING_EFFORTS_WITHOUT_NONE = frozenset({"low", "medium", "high", "xhigh", "max"})
# Retain the existing public constants for callers importing them.
GPT_5_6_REASONING_EFFORTS = OPENAI_REASONING_EFFORTS
GPT_6_ASTRA_REASONING_EFFORTS = REASONING_EFFORTS_WITHOUT_NONE
NON_REASONING_ONLY = frozenset({"none"})
NO_REASONING_EFFORTS = frozenset()
OPENAI_TEXT_VERBOSITY_LEVELS = frozenset({"low", "medium", "high"})


class OPENAI_MODEL(str, Enum):
    GPT_4_1 = "gpt-4.1"
    GPT_4_1_2025_04_14 = "gpt-4.1-2025-04-14"
    GPT_4_1_MINI_2025_04_14 = "gpt-4.1-mini-2025-04-14"
    GPT_4_1_MINI = "gpt-4.1-mini"
    GPT_4_5_PREVIEW = "gpt-4.5-preview"
    GPT_4_5_PREVIEW_2025_02_27 = "gpt-4.5-preview-2025-02-27"
    GPT_4_o = "gpt-4o"
    GPT_4_o_2024_05_13 = "gpt-4o-2024-05-13"
    GPT_4_o_2024_08_06 = "gpt-4o-2024-08-06"
    GPT_4_o_CHATGPT_LATEST = "chatgpt-4o-latest"
    GPT_4_o_MINI = "gpt-4o-mini"
    GPT_4_o_MINI_2024_07_18 = "gpt-4o-mini-2024-07-18"
    GPT_4_TURBO_2024_04_09 = "gpt-4-turbo-2024-04-09"
    GPT_4_TURBO = "gpt_4_turbo"
    GPT_4_TURBO_PREVIEW = "gpt-4-turbo-preview"
    GPT_4_0125_PREVIEW = "gpt-4-0125-preview"
    GPT_4_TURBO_1106_PREVIEW = "gpt_4_turbo_1106_preview"
    GPT_4_VISION_PREVIEW = "gpt-4-vision-preview"
    GPT_3_5_TURBO = "gpt_3_5_turbo"
    GPT_3_5_TURBO_1106 = "gpt-3.5-turbo-1106"
    GPT_3_5_TURBO_0613 = "gpt_3_5_turbo_0613"
    GPT_3_5_TURBO_16k = "gpt_3_5_turbo_16k"
    GPT_3_5_TURBO_0125 = "gpt-3.5-turbo-0125"
    ADA_002_EMBEDDING = "text-embedding-ada-002"
    TEXT_EMBEDDING_3_LARGE = "text-embedding-3-large"
    TEXT_EMBEDDING_3_SMALL = "text-embedding-3-small"
    O1_PREVIEW = "o1-preview"
    O1_PREVIEW_2024_09_12 = "o1-preview-2024-09-12"
    O1_MINI = "o1-mini"
    O1_MINI_2024_09_12 = "o1-mini-2024-09-12"
    GPT_5_NANO = "gpt-5-nano"
    GPT_5 = "gpt-5"
    GPT_5_MINI_2025_08_07 = "gpt-5-mini-2025-08-07"
    GPT_5_MINI = "gpt-5-mini"
    GPT_5_NANO_2025_08_07 = "gpt-5-nano-2025-08-07"
    GPT_5_CHAT_LATEST = "gpt-5-chat-latest"
    GPT_5_2025_08_07 = "gpt-5-2025-08-07"
    GPT_5_2_2025_12_11 = "gpt-5.2-2025-12-11"
    GPT_5_2_CHAT_LATEST = "gpt-5.2-chat-latest"
    GPT_5_2 = "gpt-5.2"
    GPT_5_4 = "gpt-5.4"
    GPT_5_4_2026_03_05 = "gpt-5.4-2026-03-05"
    GPT_5_4_MINI = "gpt-5.4-mini"
    GPT_5_4_MINI_2026_03_17 = "gpt-5.4-mini-2026-03-17"
    GPT_5_4_NANO = "gpt-5.4-nano"
    GPT_5_4_NANO_2026_03_17 = "gpt-5.4-nano-2026-03-17"
    GPT_5_6 = "gpt-5.6"
    GPT_5_6_LUNA = "gpt-5.6-luna"
    GPT_5_6_TERRA = "gpt-5.6-terra"
    GPT_5_6_SOL = "gpt-5.6-sol"
    GPT_6_ASTRA = "gpt-6-astra"
    GPT_6_2_ASTRA = "gpt-6.2-astra"
    GPT_6_2_SOL = "gpt-6.2-sol"
    GPT_6_1_TERRA = "gpt-6.1-terra"
    GPT_6_LUNA = "gpt-6-luna"

    @classmethod
    def by_model_key(cls, model_key):
        if model_key.startswith("openai."):
            model_key = model_key[7:]
        for model in cls:
            if model.model_key == model_key:
                return model
        raise ValueError(f"Unknown model_key: {model_key}")

    def calc_model_key(self):
        return "openai." + self.model_key

    @classmethod
    def register_ai_models(cls):
        AIModel.add_enum_members(cls, "openai")


add_enum_repr_attr(OPENAI_MODEL)


OPENAI_MODEL_ATTRIBUTES = {
    OPENAI_MODEL.GPT_4_1: {
        "model_key": "gpt-4.1",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_1_2025_04_14: {
        "model_key": "gpt-4.1-2025-04-14",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_1_MINI_2025_04_14: {
        "model_key": "gpt-4.1-mini-2025-04-14",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_1_MINI: {
        "model_key": "gpt-4.1-mini",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_5_PREVIEW: {
        "model_key": "gpt-4.5-preview",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_5_PREVIEW_2025_02_27: {
        "model_key": "gpt-4.5-preview-2025-02-27",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_o: {
        "model_key": "gpt-4o",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_o_2024_05_13: {
        "model_key": "gpt-4o-2024-05-13",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_o_2024_08_06: {
        "model_key": "gpt-4o-2024-08-06",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_o_CHATGPT_LATEST: {
        "model_key": "chatgpt-4o-latest",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_TURBO: {
        "model_key": "gpt-4-0125-preview",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": False,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_TURBO_2024_04_09: {
        "model_key": "gpt-4-turbo-2024-04-09",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_TURBO_PREVIEW: {
        "model_key": "gpt-4-turbo-preview",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": False,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_0125_PREVIEW: {
        "model_key": "gpt-4-0125-preview",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": False,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_TURBO_1106_PREVIEW: {
        "model_key": "gpt-4-1106-preview",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": False,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_VISION_PREVIEW: {
        "model_key": "gpt-4-vision-preview",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_3_5_TURBO: {
        "model_key": "gpt-3.5-turbo",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": False,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_3_5_TURBO_1106: {
        "model_key": "gpt-3.5-turbo-1106",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": False,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_3_5_TURBO_16k: {
        "model_key": "gpt-3.5-turbo-16k",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": False,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_3_5_TURBO_0125: {
        "model_key": "gpt-3.5-turbo-0125",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": False,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_3_5_TURBO_0613: {
        "model_key": "gpt-3.5-turbo-0613",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": False,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.ADA_002_EMBEDDING: {
        "model_key": "text-embedding-ada-002",
        "api_types": [AIApiType.EMBEDDINGS],
        "expensive": False,
        "supports_vision": False,
        "embeddings_dimensions": 1536,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.TEXT_EMBEDDING_3_LARGE: {
        "model_key": "text-embedding-3-large",
        "api_types": [AIApiType.EMBEDDINGS],
        "expensive": False,
        "supports_vision": False,
        "embeddings_dimensions": 3072,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.TEXT_EMBEDDING_3_SMALL: {
        "model_key": "text-embedding-3-small",
        "api_types": [AIApiType.EMBEDDINGS],
        "expensive": False,
        "supports_vision": False,
        "embeddings_dimensions": 1536,
        "requires_max_completion_tokens": False,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_o_MINI: {
        "model_key": "gpt-4o-mini",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_4_o_MINI_2024_07_18: {
        "model_key": "gpt-4o-mini-2024-07-18",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": True,
        "supports_reasoning": False,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.O1_PREVIEW: {
        "model_key": "o1-preview",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": True,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.O1_PREVIEW_2024_09_12: {
        "model_key": "o1-preview-2024-09-12",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": True,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.O1_MINI: {
        "model_key": "o1-mini",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": True,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.O1_MINI_2024_09_12: {
        "model_key": "o1-mini-2024-09-12",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": True,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_NANO: {
        "model_key": "gpt-5-nano",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5: {
        "model_key": "gpt-5",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_MINI_2025_08_07: {
        "model_key": "gpt-5-mini-2025-08-07",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_MINI: {
        "model_key": "gpt-5-mini",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_NANO_2025_08_07: {
        "model_key": "gpt-5-nano-2025-08-07",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_CHAT_LATEST: {
        "model_key": "gpt-5-chat-latest",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_2025_08_07: {
        "model_key": "gpt-5-2025-08-07",
        "api_types": [AIApiType.CHAT_COMPLETIONS],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_2_2025_12_11: {
        "model_key": "gpt-5.2-2025-12-11",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_2_CHAT_LATEST: {
        "model_key": "gpt-5.2-chat-latest",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_2: {
        "model_key": "gpt-5.2",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_4: {
        "model_key": "gpt-5.4",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_4_2026_03_05: {
        "model_key": "gpt-5.4-2026-03-05",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_4_MINI: {
        "model_key": "gpt-5.4-mini",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_4_MINI_2026_03_17: {
        "model_key": "gpt-5.4-mini-2026-03-17",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_4_NANO: {
        "model_key": "gpt-5.4-nano",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_4_NANO_2026_03_17: {
        "model_key": "gpt-5.4-nano-2026-03-17",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_6: {
        "model_key": "gpt-5.6",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_6_LUNA: {
        "model_key": "gpt-5.6-luna",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_6_TERRA: {
        "model_key": "gpt-5.6-terra",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_5_6_SOL: {
        "model_key": "gpt-5.6-sol",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_5_6_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    OPENAI_MODEL.GPT_6_ASTRA: {
        "model_key": "gpt-6-astra",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": GPT_6_ASTRA_REASONING_EFFORTS,
        "supports_chat_completions_tools": False,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {},
        "response_include_reasoning_efforts": {},
    },
    # https://developers.openai.com/api/docs/models/gpt-6.2-astra
    OPENAI_MODEL.GPT_6_2_ASTRA: {
        "model_key": "gpt-6.2-astra",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": REASONING_EFFORTS_WITHOUT_NONE,
        "supports_chat_completions_tools": False,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {
            "temperature": NO_REASONING_EFFORTS,
            "top_p": NO_REASONING_EFFORTS,
            "logprobs": NO_REASONING_EFFORTS,
            "top_logprobs": NO_REASONING_EFFORTS,
        },
        "response_include_reasoning_efforts": {
            "message.output_text.logprobs": NO_REASONING_EFFORTS,
        },
    },
    # https://developers.openai.com/api/docs/models/gpt-6.2-sol
    OPENAI_MODEL.GPT_6_2_SOL: {
        "model_key": "gpt-6.2-sol",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": False,
        "supports_reasoning": True,
        "supported_reasoning_efforts": REASONING_EFFORTS_WITHOUT_NONE,
        "supports_chat_completions_tools": False,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {
            "temperature": NO_REASONING_EFFORTS,
            "top_p": NO_REASONING_EFFORTS,
            "logprobs": NO_REASONING_EFFORTS,
            "top_logprobs": NO_REASONING_EFFORTS,
        },
        "response_include_reasoning_efforts": {
            "message.output_text.logprobs": NO_REASONING_EFFORTS,
        },
    },
    # https://developers.openai.com/api/docs/models/gpt-6.1-terra
    OPENAI_MODEL.GPT_6_1_TERRA: {
        "model_key": "gpt-6.1-terra",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": True,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": True,
        "supports_reasoning": True,
        "supported_reasoning_efforts": OPENAI_REASONING_EFFORTS,
        "supports_chat_completions_tools": False,
        "chat_completions_tools_reasoning_efforts": None,
        "parameter_reasoning_efforts": {
            "temperature": NON_REASONING_ONLY,
            "top_p": NON_REASONING_ONLY,
            "logprobs": NON_REASONING_ONLY,
            "top_logprobs": NON_REASONING_ONLY,
        },
        "response_include_reasoning_efforts": {
            "message.output_text.logprobs": NON_REASONING_ONLY,
        },
    },
    # https://developers.openai.com/api/docs/models/gpt-6-luna
    OPENAI_MODEL.GPT_6_LUNA: {
        "model_key": "gpt-6-luna",
        "api_types": [AIApiType.CHAT_COMPLETIONS, AIApiType.RESPONSES],
        "expensive": False,
        "supports_vision": True,
        "embeddings_dimensions": None,
        "requires_max_completion_tokens": True,
        "supports_temperature": True,
        "supports_reasoning": True,
        "supported_reasoning_efforts": OPENAI_REASONING_EFFORTS,
        "supports_chat_completions_tools": True,
        "chat_completions_tools_reasoning_efforts": NON_REASONING_ONLY,
        "parameter_reasoning_efforts": {
            "temperature": NON_REASONING_ONLY,
            "top_p": NON_REASONING_ONLY,
            "logprobs": NON_REASONING_ONLY,
            "top_logprobs": NON_REASONING_ONLY,
        },
        "response_include_reasoning_efforts": {
            "message.output_text.logprobs": NON_REASONING_ONLY,
        },
    },
}

add_enum_attrs(OPENAI_MODEL_ATTRIBUTES)


def supported_reasoning_efforts(model):
    """Return the reasoning efforts supported by a known OpenAI model.

    Known models declare their effort set explicitly in the metadata table.
    Unknown model IDs retain the historical GPT-5.6 effort set.
    """

    try:
        model_enum = OPENAI_MODEL(model)
    except ValueError:
        return GPT_5_6_REASONING_EFFORTS

    return model_enum.supported_reasoning_efforts


def validate_reasoning_effort(model, reasoning_effort):
    """Raise ValueError when a reasoning effort is unsupported by ``model``."""

    allowed_efforts = supported_reasoning_efforts(model)
    if reasoning_effort not in allowed_efforts:
        allowed = ", ".join(sorted(allowed_efforts))
        raise ValueError(
            f"reasoning_effort must be one of {allowed}, got {reasoning_effort!r}"
        )


def model_requires_max_completion_tokens(model):
    """Return whether a known model uses ``max_completion_tokens``."""

    try:
        model_enum = OPENAI_MODEL(model)
    except ValueError:
        return False

    return bool(getattr(model_enum, "requires_max_completion_tokens", False))


def model_supports_chat_completions_tools(model, reasoning_effort=None):
    """Return whether a model accepts Chat Completions tool calls."""

    try:
        model_enum = OPENAI_MODEL(model)
    except ValueError:
        return True

    allowed_efforts = model_enum.chat_completions_tools_reasoning_efforts
    return model_enum.supports_chat_completions_tools and (
        allowed_efforts is None or reasoning_effort in allowed_efforts
    )


def prepare_openai_request(model, api_type, request):
    """Validate final controls and omit unsupported options using enum metadata.

    Call after merging request overrides. Unknown model IDs retain pass-through
    behavior. The input dictionary is not modified.

    Sampling compatibility:
    https://developers.openai.com/api/docs/guides/latest-model
    https://developers.openai.com/api/docs/guides/latest-model/gpt-6-astra
    """
    request = dict(request)
    model = request.get("model", model)
    try:
        model_enum = OPENAI_MODEL(model)
    except ValueError:
        return request

    if api_type == AIApiType.RESPONSES:
        reasoning = request.get("reasoning")
        effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    else:
        effort = request.get("reasoning_effort")
    if effort is not None:
        validate_reasoning_effort(model, effort)

    if api_type == AIApiType.CHAT_COMPLETIONS and request.get("tools"):
        if not model_supports_chat_completions_tools(model, effort):
            raise ValueError(
                f"Model {model} does not support tool calling through Chat Completions "
                f"with reasoning_effort={effort!r}; use Responses or a supported effort"
            )

    for parameter, allowed_efforts in model_enum.parameter_reasoning_efforts.items():
        if effort not in allowed_efforts:
            request.pop(parameter, None)
    if api_type == AIApiType.RESPONSES and request.get("include") is not None:
        restrictions = model_enum.response_include_reasoning_efforts
        request["include"] = [
            item
            for item in request["include"]
            if item not in restrictions or effort in restrictions[item]
        ]
    return request
