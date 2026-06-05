"""Use sglang's real chat preprocessing before calling apply_chat_template."""

from types import SimpleNamespace
from typing import Any

from transformers import AutoConfig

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


class _TokenizingPromptTokenizer:
    """Tokenizer shim that lets sglang produce real prompt token ids."""

    def __init__(self, processor: Any):
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.chat_template = self.tokenizer.chat_template
        self.bos_token_id = getattr(self.tokenizer, "bos_token_id", None)

    def apply_chat_template(self, *args: Any, **kwargs: Any) -> list[int]:
        return self.tokenizer.apply_chat_template(*args, **kwargs)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(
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


def _new_sglang_tokenizing_serving(processor: Any, sglang: SglangChatApi) -> Any:
    serving = sglang.OpenAIServingChat.__new__(sglang.OpenAIServingChat)
    tokenizer = getattr(processor, "tokenizer", processor)
    serving.tokenizer_manager = SimpleNamespace(
        tokenizer=_TokenizingPromptTokenizer(processor),
    )
    serving.template_manager = SimpleNamespace(
        chat_template_name=None,
        jinja_template_content_format=sglang.detect_template_format(
            tokenizer.chat_template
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


def multimodal_input_tokens_with_sglang(
    request: dict[str, Any],
    processor: Any,
) -> list[int]:
    """Build expanded multimodal input ids through sglang's Qwen-VL processor."""
    sglang = load_sglang_chat_api()
    chat_request = sglang.ChatCompletionRequest(**request)
    serving = _new_sglang_tokenizing_serving(processor, sglang)
    message_result = serving._process_messages(chat_request, is_multimodal=True)
    prompt = message_result.prompt or _decode_prompt_ids(
        message_result.prompt_ids,
        processor.tokenizer,
    )
    image_data = message_result.image_data or []

    from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

    hf_config = AutoConfig.from_pretrained(
        request["model"],
        trust_remote_code=True,
    )
    server_args = SimpleNamespace(
        mm_process_config={},
        disable_fast_image_processor=True,
        keep_mm_feature_on_device=False,
        skip_tokenizer_init=False,
    )
    mm_processor = QwenVLImageProcessor(
        hf_config,
        server_args,
        processor,
        transport_mode=None,
        skip_mm_pool=True,
    )
    base_output = mm_processor.load_mm_data(
        prompt=prompt,
        multimodal_tokens=mm_processor.mm_tokens,
        image_data=image_data,
        video_data=None,
        audio_data=None,
    )
    _, input_ids, _ = mm_processor.process_and_combine_mm_data(
        base_output,
        mm_processor.mm_tokens,
    )
    return input_ids.flatten().tolist()
