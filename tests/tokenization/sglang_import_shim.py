"""Load the small slice of sglang used by tokenization tests.

The tests install sglang without its transitive runtime dependencies. This file
only makes Python imports work: package placeholders point at real sglang source
files, and server/runtime-only imports are stubbed so they fail if executed.
"""

import importlib
import importlib.metadata
import json
import sys
import types
from base64 import b64decode
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import cache
from io import BytesIO
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SglangChatApi:
    ChatCompletionRequest: type
    OpenAIServingChat: type
    detect_template_format: Callable[[str], str]


@dataclass
class _ImageData:
    url: str
    detail: str = "auto"
    max_dynamic_patch: int | None = None


class _EnvValue:
    def __init__(self, value: Any):
        self.value = value

    def get(self) -> Any:
        return self.value

    def is_set(self) -> bool:
        return False


class _EnvValues:
    SGLANG_USE_CUDA_IPC_TRANSPORT = _EnvValue(False)
    SGLANG_USE_IPC_POOL_HANDLE_CACHE = _EnvValue(False)


class _Logger:
    def debug(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def info(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def warning(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def warning_once(self, *_args: Any, **_kwargs: Any) -> None:
        pass


class _Modality(Enum):
    IMAGE = auto()
    VIDEO = auto()
    AUDIO = auto()


class _MultimodalInputFormat(Enum):
    PROCESSOR_OUTPUT = auto()
    PRECOMPUTED_EMBEDDING = auto()


@dataclass
class _MultimodalDataItem:
    modality: _Modality
    feature: Any | None = None
    offsets: list[tuple[int, int]] = field(default_factory=list)
    model_specific_data: dict[str, Any] = field(default_factory=dict)
    format: _MultimodalInputFormat | None = None
    precomputed_embeddings: Any | None = None

    def __init__(self, modality: _Modality, **kwargs: Any):
        self.modality = modality
        self.feature = kwargs.pop("feature", None)
        self.offsets = kwargs.pop("offsets", [])
        self.model_specific_data = kwargs.pop("model_specific_data", {})
        self.format = kwargs.pop("format", None)
        self.precomputed_embeddings = kwargs.pop("precomputed_embeddings", None)
        for key, value in kwargs.items():
            setattr(self, key, value)

    def set(self, attr_name: str, value: Any) -> None:
        if attr_name == "feature":
            self.feature = value
        else:
            self.model_specific_data[attr_name] = value
            setattr(self, attr_name, value)

    def is_audio(self) -> bool:
        return self.modality == _Modality.AUDIO


@dataclass
class _MultimodalProcessorOutput:
    input_ids: Any
    mm_items: list[_MultimodalDataItem]
    im_start_id: int | None = None
    im_end_id: int | None = None
    im_token_id: int | None = None
    video_token_id: int | None = None
    audio_token_id: int | None = None
    mrope_positions: Any | None = None
    mrope_position_delta: Any | None = None


def _convert_json_schema_to_str(json_schema: Any) -> str:
    if isinstance(json_schema, dict):
        return json.dumps(json_schema)
    if isinstance(json_schema, str):
        return json_schema
    if hasattr(json_schema, "model_json_schema"):
        return json.dumps(json_schema.model_json_schema())
    raise ValueError("json_schema must be a dict, string, or pydantic model")


def _load_image(data: Any, _use_gpu_decode: bool) -> tuple[Any, None]:
    from PIL import Image

    url = data.url if isinstance(data, _ImageData) else data
    if isinstance(url, str) and "base64," in url:
        image_bytes = b64decode(url.split("base64,", 1)[1])
        return Image.open(BytesIO(image_bytes)), None
    if isinstance(url, bytes):
        return Image.open(BytesIO(url)), None
    return Image.open(url), None


def _load_video(*_args: Any, **_kwargs: Any) -> None:
    raise AssertionError("video loading is not supported in tokenization tests")


def _load_audio(*_args: Any, **_kwargs: Any) -> None:
    raise AssertionError("audio loading is not supported in tokenization tests")


def _false() -> bool:
    return False


def _true() -> bool:
    return True


def _global_server_args() -> Any:
    return types.SimpleNamespace(
        rl_on_policy_target=None,
        skip_tokenizer_init=False,
    )


def _get_new_expanded_mm_items(items: Any) -> Any:
    return items


class _MRotaryEmbedding:
    @staticmethod
    def get_rope_index(*_args: Any, **_kwargs: Any) -> tuple[None, None]:
        return None, None


class _VideoDecoderWrapper:
    pass


class _ModelClass:
    pass


def _sglang_package_dir() -> Path:
    dist = importlib.metadata.distribution("sglang")
    package_dir = Path(dist.locate_file("sglang"))
    if not package_dir.is_dir():
        raise RuntimeError(f"sglang package directory not found: {package_dir}")
    return package_dir


def _package(name: str, path: Path) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    return module


def _module(module_name: str, **attrs: Any) -> types.ModuleType:
    module = types.ModuleType(module_name)
    for attr_name, value in attrs.items():
        setattr(module, attr_name, value)
    return module


def _unreachable(name: str):
    def fail(*_args: Any, **_kwargs: Any):
        raise AssertionError(f"unexpected call into sglang import stub: {name}")

    return fail


def _unreachable_module(
    module_name: str,
    *function_names: str,
) -> types.ModuleType:
    return _module(
        module_name,
        **{
            function_name: _unreachable(f"{module_name}.{function_name}")
            for function_name in function_names
        },
    )


def _install_real_sglang_package_paths(root: Path) -> None:
    """Install package placeholders that still load real files below them."""
    package_paths = {
        "sglang": root,
        "sglang.srt": root / "srt",
        "sglang.srt.entrypoints": root / "srt" / "entrypoints",
        "sglang.srt.entrypoints.openai": root / "srt" / "entrypoints" / "openai",
        "sglang.srt.function_call": root / "srt" / "function_call",
        "sglang.srt.layers": root / "srt" / "layers",
        "sglang.srt.managers": root / "srt" / "managers",
        "sglang.srt.models": root / "srt" / "models",
        "sglang.srt.multimodal": root / "srt" / "multimodal",
        "sglang.srt.multimodal.processors": root / "srt" / "multimodal" / "processors",
        "sglang.srt.parser": root / "srt" / "parser",
        "sglang.srt.utils": root / "srt" / "utils",
    }
    for name, path in package_paths.items():
        sys.modules[name] = _package(name, path)


def _install_import_only_runtime_stubs() -> None:
    """Stub imports required to define OpenAIServingChat, not to render prompts."""
    concrete_stubs = {
        "sglang.utils": {
            "convert_json_schema_to_str": _convert_json_schema_to_str,
            "logger": _Logger(),
        },
        "sglang.srt.layers.rotary_embedding": {
            "MRotaryEmbedding": _MRotaryEmbedding,
        },
        "sglang.srt.managers.schedule_batch": {
            "Modality": _Modality,
            "MultimodalDataItem": _MultimodalDataItem,
            "MultimodalInputFormat": _MultimodalInputFormat,
            "MultimodalProcessorOutput": _MultimodalProcessorOutput,
        },
        "sglang.srt.managers.mm_utils": {
            "get_new_expanded_mm_items": _get_new_expanded_mm_items,
        },
        "sglang.srt.models.qwen2_5_vl": {
            "Qwen2_5_VLForConditionalGeneration": _ModelClass,
        },
        "sglang.srt.models.qwen2_vl": {
            "Qwen2VLForConditionalGeneration": _ModelClass,
        },
        "sglang.srt.models.qwen3_5": {
            "Qwen3_5ForConditionalGeneration": _ModelClass,
            "Qwen3_5MoeForConditionalGeneration": _ModelClass,
        },
        "sglang.srt.models.qwen3_omni_moe": {
            "Qwen3OmniMoeForConditionalGeneration": _ModelClass,
        },
        "sglang.srt.models.qwen3_vl": {
            "Qwen3VLForConditionalGeneration": _ModelClass,
        },
        "sglang.srt.models.qwen3_vl_moe": {
            "Qwen3VLMoeForConditionalGeneration": _ModelClass,
        },
        "sglang.srt.server_args": {
            "get_global_server_args": _global_server_args,
        },
        "sglang.srt.utils": {
            "ImageData": _ImageData,
            "envs": _EnvValues(),
            "is_cpu": _true,
            "is_cuda": _false,
            "is_npu": _false,
            "is_xpu": _false,
            "cpu_has_amx_support": _false,
            "load_audio": _load_audio,
            "load_image": _load_image,
            "load_video": _load_video,
            "logger": _Logger(),
        },
        "sglang.srt.utils.cuda_ipc_transport_utils": {
            "MM_FEATURE_CACHE_SIZE": 0,
            "MM_ITEM_MEMORY_POOL_RECYCLE_INTERVAL": 0,
            "CudaIpcTensorTransportProxy": object,
            "MmItemMemoryPool": object,
        },
        "sglang.srt.utils.video_decoder": {
            "VideoDecoderWrapper": _VideoDecoderWrapper,
        },
        "fastapi": {"Request": object},
        "fastapi.responses": {
            "ORJSONResponse": object,
            "StreamingResponse": object,
        },
        "jsonschema": {
            "Draft202012Validator": object,
            "SchemaError": Exception,
        },
        "sglang.srt.entrypoints.openai.serving_base": {
            "OpenAIServingBase": object,
        },
        "sglang.srt.managers.io_struct": {"GenerateReqInput": object},
        "sglang.srt.parser.reasoning_parser": {"ReasoningParser": object},
    }
    unreachable_stubs = {
        "sglang.srt.entrypoints.openai.encoding_dsv32": ("encode_messages",),
        "sglang.srt.parser.conversation": ("generate_chat_conv",),
    }

    for module_name, attrs in concrete_stubs.items():
        sys.modules[module_name] = _module(module_name, **attrs)
    for module_name, function_names in unreachable_stubs.items():
        sys.modules[module_name] = _unreachable_module(module_name, *function_names)


def _install_minimal_sglang_imports() -> None:
    _install_real_sglang_package_paths(_sglang_package_dir())
    _install_import_only_runtime_stubs()


@cache
def load_sglang_chat_api() -> SglangChatApi:
    _install_minimal_sglang_imports()

    protocol = importlib.import_module("sglang.srt.entrypoints.openai.protocol")
    jinja_template_utils = importlib.import_module(
        "sglang.srt.parser.jinja_template_utils"
    )
    serving_chat = importlib.import_module(
        "sglang.srt.entrypoints.openai.serving_chat"
    )

    return SglangChatApi(
        ChatCompletionRequest=protocol.ChatCompletionRequest,
        OpenAIServingChat=serving_chat.OpenAIServingChat,
        detect_template_format=jinja_template_utils.detect_jinja_template_content_format,
    )
