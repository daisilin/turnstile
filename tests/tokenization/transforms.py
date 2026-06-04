"""Use sglang's real chat preprocessing before calling apply_chat_template."""

import json
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel

from sglang_import_shim import SglangChatApi, load_sglang_chat_api


class _FunctionDef(BaseModel):
    description: str | None = None
    name: str
    parameters: dict[str, Any] | None = None
    strict: bool = False


class _ToolParam(BaseModel):
    type: str
    function: _FunctionDef


def normalize_tools_for_template(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize tools via pydantic model_dump(), matching sglang's behavior."""
    return [_ToolParam(**tool).model_dump() for tool in tools]


def prepare_messages_for_template(
    messages: list[dict[str, Any]], *, preserve_multimodal_content: bool
) -> list[dict[str, Any]]:
    """Apply the message normalization that happens before HF chat templates."""
    messages = deepcopy(messages)
    for msg in messages:
        if isinstance(msg.get("content"), list) and preserve_multimodal_content:
            content = []
            for part in msg["content"]:
                if part.get("type") == "text":
                    content.append(part)
                elif part.get("type") == "image_url":
                    content.append({"type": "image", "image": "<turnstile-image>"})
            msg["content"] = content
        elif isinstance(msg.get("content"), list):
            msg["content"] = "".join(
                part["text"]
                for part in msg["content"]
                if part.get("type") == "text" and "text" in part
            )

        for tc in msg.get("tool_calls") or []:
            func = tc.get("function", {})
            if isinstance(func.get("arguments"), str):
                try:
                    func["arguments"] = json.loads(func["arguments"])
                except json.JSONDecodeError:
                    pass

    return messages


class _StringPromptTokenizer:
    """Tokenizer shim that keeps sglang's template application in string-space."""

    def __init__(self, processor: Any):
        self.processor = processor
        self.chat_template = processor.chat_template
        self.bos_token_id = getattr(processor, "bos_token_id", None)

    def apply_chat_template(self, *args: Any, **kwargs: Any) -> str:
        kwargs["tokenize"] = False
        return self.processor.apply_chat_template(*args, **kwargs)

    def encode(self, text: str) -> list[int]:
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        return tokenizer.encode(text, add_special_tokens=False)

    def decode(self, tokens: list[int]) -> str:
        return self.processor.decode(
            tokens,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )


def _new_sglang_serving(processor: Any, sglang: SglangChatApi) -> Any:
    serving = sglang.OpenAIServingChat.__new__(sglang.OpenAIServingChat)
    serving.tokenizer_manager = SimpleNamespace(
        tokenizer=_StringPromptTokenizer(processor),
    )
    serving.template_manager = SimpleNamespace(
        chat_template_name=None,
        jinja_template_content_format=sglang.detect_template_format(
            processor.chat_template
        ),
    )
    serving.tool_call_parser = None
    serving.reasoning_parser = None
    serving.is_gpt_oss = False
    serving.use_dpsk_v32_encoding = False
    return serving


def _decode_prompt_ids(prompt_ids: str | list[int], processor: Any) -> str:
    if isinstance(prompt_ids, str):
        return prompt_ids
    return processor.decode(
        prompt_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def render_request_with_sglang(
    request: dict[str, Any],
    processor: Any,
) -> str:
    """Render prompt text through sglang's real OpenAI chat preprocessing."""
    sglang = load_sglang_chat_api()
    chat_request = sglang.ChatCompletionRequest(**request)
    serving = _new_sglang_serving(processor, sglang)
    result = serving._process_messages(chat_request, is_multimodal=False)
    return _decode_prompt_ids(result.prompt_ids, processor)
