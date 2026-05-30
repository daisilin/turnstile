"""Use sglang's real chat preprocessing before calling apply_chat_template."""

from types import SimpleNamespace
from typing import Any

from sglang_import_shim import SglangChatApi, load_sglang_chat_api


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
