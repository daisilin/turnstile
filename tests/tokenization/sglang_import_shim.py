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
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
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


def _convert_json_schema_to_str(json_schema: Any) -> str:
    if isinstance(json_schema, dict):
        return json.dumps(json_schema)
    if isinstance(json_schema, str):
        return json_schema
    if hasattr(json_schema, "model_json_schema"):
        return json.dumps(json_schema.model_json_schema())
    raise ValueError("json_schema must be a dict, string, or pydantic model")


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
        "sglang.srt.managers": root / "srt" / "managers",
        "sglang.srt.parser": root / "srt" / "parser",
    }
    for name, path in package_paths.items():
        sys.modules[name] = _package(name, path)


def _install_import_only_runtime_stubs() -> None:
    """Stub imports required to define OpenAIServingChat, not to render prompts."""
    concrete_stubs = {
        "sglang.utils": {
            "convert_json_schema_to_str": _convert_json_schema_to_str,
        },
        "sglang.srt.utils": {"ImageData": _ImageData},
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
        "sglang.srt.entrypoints.openai.usage_processor": {
            "UsageProcessor": object,
        },
        "sglang.srt.function_call.core_types": {"ToolCallItem": object},
        "sglang.srt.function_call.function_call_parser": {
            "FunctionCallParser": object,
        },
        "sglang.srt.function_call.json_array_parser": {
            "JsonArrayParser": object,
        },
        "sglang.srt.managers.io_struct": {"GenerateReqInput": object},
        "sglang.srt.parser.reasoning_parser": {"ReasoningParser": object},
    }
    unreachable_stubs = {
        "sglang.srt.entrypoints.openai.encoding_dsv32": ("encode_messages",),
        "sglang.srt.entrypoints.openai.utils": (
            "process_cached_tokens_details_from_ret",
            "process_hidden_states_from_ret",
            "process_routed_experts_from_ret",
            "should_include_usage",
            "to_openai_style_logprobs",
        ),
        "sglang.srt.function_call.utils": ("get_json_schema_constraint",),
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
