"""Verify that fixture input tokens decode to sglang's canonical prompt text.

This checks that turnstile's Rust pipeline (minijinja + tokenizers crate)
matches real sglang OpenAI chat preprocessing in string-space. Equivalent
prompt text can have different token segmentations, so this test does not
require the HF tokenizer to reproduce the exact fixture token IDs.
"""

import json
from base64 import b64decode
from dataclasses import dataclass
from io import BytesIO

import pytest

from conftest import (
    FIXTURES_DIR,
    MODEL_CONFIGS,
    alias_for_model,
    get_image_processor,
    get_processor,
)
from transforms import (
    normalize_tools_for_template,
    prepare_messages_for_template,
    render_request_with_sglang,
)


@dataclass(frozen=True)
class PromptTextMismatch:
    reason: str
    turnstile_prompt: str
    sglang_prompt: str


@dataclass(frozen=True)
class PromptRenderError:
    reason: str
    turnstile_prompt: str
    sglang_error: str


@dataclass(frozen=True)
class RenderResult:
    case_name: str
    request_name: str
    alias: str
    turnstile_prompt: str
    sglang_prompt: str | None
    sglang_error: str | None


PROMPT_TEXT_MISMATCH_BLACKLIST: dict[tuple[str, str], PromptTextMismatch] = {
    # Stateful replay: the client echoes assistant content that already contains
    # the generated <tool_call> XML plus structured tool_calls for the same call.
    # Sglang's stateless template renders both representations, while Turnstile
    # replays the original assistant output tokens and appends only the suffix.
    (
        "tool_call_content_and_tool_calls_duplication",
        "request_2",
    ): PromptTextMismatch(
        reason="stateful assistant replay avoids duplicate structured tool_call rendering",
        turnstile_prompt=r"""<|im_start|>system
You are a helpful assistant that can run shell commands.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"description": "Execute a bash command in the container.", "name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The bash command to execute"}}, "required": ["command"]}, "strict": false}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
List all Python test files in the project.<|im_end|>
<|im_start|>assistant
<think>
I need to find all Python test files in the project directory.
</think>

<tool_call>
{"name": "bash", "arguments": {"command": "find /workspace -name test_*.py -type f"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
/workspace/tests/test_parser.py
/workspace/tests/test_utils.py
</tool_response><|im_end|>
<|im_start|>user
Run the parser tests.<|im_end|>
<|im_start|>assistant
""",
        sglang_prompt=r"""<|im_start|>system
You are a helpful assistant that can run shell commands.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"description": "Execute a bash command in the container.", "name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The bash command to execute"}}, "required": ["command"]}, "strict": false}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
List all Python test files in the project.<|im_end|>
<|im_start|>assistant
<think>
I need to find all Python test files in the project directory.
</think>

<tool_call>
{"name": "bash", "arguments": {"command": "find /workspace -name test_*.py -type f"}}
</tool_call>
<tool_call>
{"name": "bash", "arguments": {"command": "find /workspace -name test_*.py -type f"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
/workspace/tests/test_parser.py
/workspace/tests/test_utils.py
</tool_response><|im_end|>
<|im_start|>user
Run the parser tests.<|im_end|>
<|im_start|>assistant
""",
    ),
    # Qwen3-VL Thinking strips historical reasoning content when rendering a
    # full message history statelessly. Turnstile statefully replays the exact
    # generated output tokens from request_1, so request_2 intentionally keeps
    # the prior reasoning span in the prefix.
    (
        "qwen3_vl_thinking_history_replay",
        "request_2",
    ): PromptTextMismatch(
        reason="stateful replay preserves Qwen3-VL Thinking historical reasoning tokens",
        turnstile_prompt=r"""<|im_start|>user
Solve 2+2.<|im_end|>
<|im_start|>assistant
<think>
private chain of thought</think>
The answer is 4.<|im_end|>
<|im_start|>user
Repeat the answer.<|im_end|>
<|im_start|>assistant
<think>
""",
        sglang_prompt=r"""<|im_start|>user
Solve 2+2.<|im_end|>
<|im_start|>assistant
The answer is 4.<|im_end|>
<|im_start|>user
Repeat the answer.<|im_end|>
<|im_start|>assistant
<think>
""",
    ),
    # Real sglang rewrites a final assistant history message to user unless
    # continue_final_message is set. Turnstile preserves the assistant role.
    (
        "tool_call_roundtrip",
        "request_1",
    ): PromptTextMismatch(
        reason="sglang rewrites final assistant history message to user",
        turnstile_prompt=r"""<|im_start|>system
You are a weather bot.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"description": "Get the weather for a location", "name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}, "strict": false}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
What's the weather in SF?<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "get_weather", "arguments": {"location": "SF"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
72F and sunny
</tool_response><|im_end|>
<|im_start|>assistant
The weather in SF is 72F and sunny.<|im_end|>
<|im_start|>assistant
""",
        sglang_prompt=r"""<|im_start|>system
You are a weather bot.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"description": "Get the weather for a location", "name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}, "strict": false}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
What's the weather in SF?<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "get_weather", "arguments": {"location": "SF"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
72F and sunny
</tool_response><|im_end|>
<|im_start|>user
The weather in SF is 72F and sunny.<|im_end|>
<|im_start|>assistant
""",
    ),
}


PROMPT_RENDER_ERROR_BLACKLIST: dict[tuple[str, str], PromptRenderError] = {
    # The structured parse_failure tool call contains invalid JSON. Real sglang
    # tries to parse assistant tool_call arguments before rendering the template.
    (
        "malformed_tool_call_invalid_escape_followup",
        "request_2",
    ): PromptRenderError(
        reason="sglang rejects malformed structured assistant tool_call arguments",
        turnstile_prompt=r"""<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"description": "Run a bash command", "name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run"}}, "required": ["command"]}, "strict": false}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
Run a command to list the files.<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "bash", "arguments": {"command": "sed -i 's/^    return paragraph/c\        paragraph = self._add_paragraph()\n        return paragraph' file.py"}}
</tool_call>
<|im_start|>user
Try again with a simpler command.<|im_end|>
<|im_start|>assistant
""",
        sglang_error="JSONDecodeError: invalid escaped character in string: line 1 column 78 (char 77)",
    ),
}


def _blacklist_reason(case_name: str, request_name: str) -> str | None:
    key = (case_name, request_name)
    if mismatch := PROMPT_TEXT_MISMATCH_BLACKLIST.get(key):
        return mismatch.reason
    if sglang_error := PROMPT_RENDER_ERROR_BLACKLIST.get(key):
        return sglang_error.reason
    return None


def _load_fixture(case_name: str, request_name: str) -> dict[str, object]:
    case_dir = FIXTURES_DIR / case_name
    return json.loads((case_dir / f"{request_name}.json").read_text())


def _request_has_images(request: dict[str, object]) -> bool:
    messages = request["messages"]
    assert isinstance(messages, list)
    for message in messages:
        assert isinstance(message, dict)
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                return True
    return False


def _render_fixture(case_name: str, request_name: str) -> RenderResult:
    fixture = _load_fixture(case_name, request_name)
    request = fixture["request"]
    assert isinstance(request, dict)
    alias = alias_for_model(request["model"])
    processor = get_processor(MODEL_CONFIGS[alias])

    turnstile_prompt = processor.decode(
        fixture["input_tokens"],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    try:
        sglang_prompt = render_request_with_sglang(request, processor)
    except Exception as exc:
        return RenderResult(
            case_name=case_name,
            request_name=request_name,
            alias=alias,
            turnstile_prompt=turnstile_prompt,
            sglang_prompt=None,
            sglang_error=f"{type(exc).__name__}: {exc}",
        )

    return RenderResult(
        case_name=case_name,
        request_name=request_name,
        alias=alias,
        turnstile_prompt=turnstile_prompt,
        sglang_prompt=sglang_prompt,
        sglang_error=None,
    )


def _render_failure_message(result: RenderResult) -> str | None:
    if result.sglang_error is not None:
        return (
            f"sglang prompt rendering failed for {result.case_name}/{result.alias}: "
            f"{result.sglang_error}"
        )

    assert result.sglang_prompt is not None
    if result.sglang_prompt != result.turnstile_prompt:
        first_diff = next(
            (
                i
                for i, (a, b) in enumerate(
                    zip(result.turnstile_prompt, result.sglang_prompt)
                )
                if a != b
            ),
            min(len(result.turnstile_prompt), len(result.sglang_prompt)),
        )
        return (
            f"Prompt text mismatch for {result.case_name}/{result.alias}:\n"
            f"  turnstile {len(result.turnstile_prompt)} chars, "
            f"sglang {len(result.sglang_prompt)} chars\n"
            f"  First divergence at char {first_diff}\n"
            f"  turnstile[{first_diff}:{first_diff+40}]: "
            f"{result.turnstile_prompt[first_diff:first_diff+40]!r}\n"
            f"  sglang   [{first_diff}:{first_diff+40}]: "
            f"{result.sglang_prompt[first_diff:first_diff+40]!r}"
        )
    return None


def test_input_prompt_text_matches_fixture(case_name: str, request_name: str) -> None:
    if reason := _blacklist_reason(case_name, request_name):
        pytest.skip(reason)

    fixture = _load_fixture(case_name, request_name)
    request = fixture["request"]
    assert isinstance(request, dict)
    if _request_has_images(request):
        pytest.skip("multimodal fixtures are checked by exact HF processor token parity")

    if error := _render_failure_message(_render_fixture(case_name, request_name)):
        pytest.fail(error)


def _images_from_messages(messages: list[dict[str, object]]) -> list[object]:
    try:
        from PIL import Image
    except ImportError:
        pytest.skip("multimodal fixture token expansion requires Pillow")

    images: list[object] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            image_url = part.get("image_url")
            assert isinstance(image_url, dict)
            url = image_url.get("url")
            assert isinstance(url, str)
            prefix = "base64,"
            assert prefix in url
            image_bytes = b64decode(url.split(prefix, 1)[1])
            images.append(Image.open(BytesIO(image_bytes)))
    return images


def _image_token_counts(image_processor: object, images: list[object]) -> list[int]:
    processed = image_processor(images=images)
    merge_size = image_processor.merge_size
    merge_area = merge_size * merge_size
    counts = []
    for grid in processed["image_grid_thw"].tolist():
        patch_count = grid[0] * grid[1] * grid[2]
        assert patch_count % merge_area == 0
        counts.append(patch_count // merge_area)
    return counts


def _expand_image_placeholders(rendered: str, image_token_counts: list[int]) -> str:
    image_token = "<|image_pad|>"
    expanded = ""
    remaining = rendered
    for count in image_token_counts:
        pos = remaining.find(image_token)
        assert pos >= 0
        expanded += remaining[:pos] + image_token * count
        remaining = remaining[pos + len(image_token) :]
    assert image_token not in remaining
    return expanded + remaining


def test_multimodal_input_tokens_match_hf_processor(
    case_name: str,
    request_name: str,
) -> None:
    fixture = _load_fixture(case_name, request_name)
    request = fixture["request"]
    assert isinstance(request, dict)
    if not _request_has_images(request):
        pytest.skip("not a multimodal fixture")

    alias = alias_for_model(request["model"])
    assert alias == "qwen3_vl_2b_instruct"
    tokenizer = get_processor(MODEL_CONFIGS[alias])
    image_processor = get_image_processor(MODEL_CONFIGS[alias])

    messages = request["messages"]
    assert isinstance(messages, list)
    images = _images_from_messages(messages)
    template_messages = prepare_messages_for_template(
        messages,
        preserve_multimodal_content=True,
    )
    tools = request.get("tools")
    if tools is not None:
        assert isinstance(tools, list)
        tools = normalize_tools_for_template(tools)

    rendered = tokenizer.apply_chat_template(
        template_messages,
        tools=tools,
        add_generation_prompt=True,
        tokenize=False,
    )
    expanded = _expand_image_placeholders(
        rendered,
        _image_token_counts(image_processor, images),
    )
    actual_tokens = tokenizer.encode(expanded, add_special_tokens=False)

    expected_tokens = fixture["input_tokens"]
    assert actual_tokens == expected_tokens, (
        f"Prompt token mismatch for {case_name}/{request_name}: "
        f"expected {len(expected_tokens)} tokens, got {len(actual_tokens)}"
    )


def test_blacklisted_prompt_text_mismatches_are_current() -> None:
    """Ensure every prompt mismatch blacklist entry is still exact."""
    for (case_name, request_name), entry in PROMPT_TEXT_MISMATCH_BLACKLIST.items():
        result = _render_fixture(case_name, request_name)

        assert result.sglang_error is None
        assert result.sglang_prompt is not None
        assert result.turnstile_prompt == entry.turnstile_prompt
        assert result.sglang_prompt == entry.sglang_prompt
        assert entry.turnstile_prompt != entry.sglang_prompt


def test_blacklisted_prompt_render_errors_are_current() -> None:
    """Ensure every render-error blacklist entry is still exact."""
    for (case_name, request_name), entry in PROMPT_RENDER_ERROR_BLACKLIST.items():
        result = _render_fixture(case_name, request_name)

        assert result.turnstile_prompt == entry.turnstile_prompt
        assert result.sglang_prompt is None
        assert result.sglang_error == entry.sglang_error
