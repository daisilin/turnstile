"""Verify that fixture input tokens decode to sglang's canonical prompt text.

This checks that turnstile's Rust pipeline (minijinja + tokenizers crate)
matches real sglang OpenAI chat preprocessing in string-space. Equivalent
prompt text can have different token segmentations, so this test does not
require the HF tokenizer to reproduce the exact fixture token IDs.
"""

import json
from dataclasses import dataclass

import pytest

from conftest import (
    FIXTURES_DIR,
    MODEL_CONFIGS,
    alias_for_model,
    get_full_processor,
    get_processor,
)
from transforms import (
    multimodal_input_tokens_with_sglang,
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
    # Accepted, documented behavior: when a Qwen3 thinking model's assistant turn
    # is a tool call with NO reasoning, the one-at-a-time render lands it in
    # trailing position and the template emits a benign empty <think></think>
    # before the tool call. A stateless sglang render (the historical turn is not
    # last) omits it. The empty block only ever appears in masked context, so it is
    # left as-is rather than special-cased; this fixture pins that behavior.
    (
        "empty_think_tool_call_no_cot",
        "request_1",
    ): PromptTextMismatch(
        reason="one-at-a-time render emits a benign empty <think> for a no-reasoning tool-call turn",
        turnstile_prompt="""<|im_start|>system
You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"description": "Get the current weather for a location.", "name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}, "strict": false}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
What's the weather in SF?<|im_end|>
<|im_start|>assistant
<think>

</think>

<tool_call>
{"name": "get_weather", "arguments": {"location": "SF"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
72F and sunny
</tool_response><|im_end|>
<|im_start|>user
What about NYC?<|im_end|>
<|im_start|>assistant
""",
        sglang_prompt="""<|im_start|>system
You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"description": "Get the current weather for a location.", "name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}, "strict": false}}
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
What about NYC?<|im_end|>
<|im_start|>assistant
""",
    ),
    # Turnstile renders new sequences one message at a time so each message lands
    # in trailing position. Consecutive tool responses therefore each get their own
    # <|im_start|>user block instead of sglang's single merged block.
    (
        "parallel_tool_calls",
        "request_1",
    ): PromptTextMismatch(
        reason="one-at-a-time rendering does not merge consecutive tool responses",
        turnstile_prompt="""<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.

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
Weather in SF and NYC?<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "get_weather", "arguments": {"location": "SF"}}
</tool_call>
<tool_call>
{"name": "get_weather", "arguments": {"location": "NYC"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
72F
</tool_response><|im_end|>
<|im_start|>user
<tool_response>
65F
</tool_response><|im_end|>
<|im_start|>assistant
""",
        sglang_prompt="""<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.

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
Weather in SF and NYC?<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "get_weather", "arguments": {"location": "SF"}}
</tool_call>
<tool_call>
{"name": "get_weather", "arguments": {"location": "NYC"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
72F
</tool_response>
<tool_response>
65F
</tool_response><|im_end|>
<|im_start|>assistant
""",
    ),
    # One-at-a-time rendering keeps each historical assistant turn in trailing
    # position, so its <think> reasoning survives where a stateless sglang render
    # strips it (the assistant precedes the latest user query).
    (
        "qwen3_tool_call_thinking",
        "request_1",
    ): PromptTextMismatch(
        reason="one-at-a-time rendering preserves Qwen3 historical reasoning in a tool turn",
        turnstile_prompt="""<|im_start|>system
You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"description": "Get the current weather for a location.", "name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City name"}}, "required": ["location"]}, "strict": false}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
What's the weather in SF?<|im_end|>
<|im_start|>assistant
<think>
I should call the weather tool to get current conditions.
</think>

Let me check that for you.
<tool_call>
{"name": "get_weather", "arguments": {"location": "San Francisco"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
72°F and sunny
</tool_response><|im_end|>
<|im_start|>user
Thanks! And in NYC?<|im_end|>
<|im_start|>assistant
""",
        sglang_prompt="""<|im_start|>system
You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"description": "Get the current weather for a location.", "name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City name"}}, "required": ["location"]}, "strict": false}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
What's the weather in SF?<|im_end|>
<|im_start|>assistant
Let me check that for you.
<tool_call>
{"name": "get_weather", "arguments": {"location": "San Francisco"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
72°F and sunny
</tool_response><|im_end|>
<|im_start|>user
Thanks! And in NYC?<|im_end|>
<|im_start|>assistant
""",
    ),
    # Qwen3 strips historical reasoning from assistant messages that precede the
    # latest genuine user query. On the prefix-append path Turnstile replays the
    # exact generated output tokens from request_1, so request_2 keeps the prior
    # reasoning span where a stateless sglang render would have stripped it.
    (
        "window_drop_preserves_thinking",
        "request_2",
    ): PromptTextMismatch(
        reason="stateful replay preserves Qwen3 historical reasoning tokens",
        turnstile_prompt="""<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant
<think>
add two and two
</think>
It is 4.
<|im_start|>user
Now multiply that by 10.<|im_end|>
<|im_start|>assistant
""",
        sglang_prompt="""<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant
It is 4.<|im_end|>
<|im_start|>user
Now multiply that by 10.<|im_end|>
<|im_start|>assistant
""",
    ),
    # After the orchestrator slides its window (dropping the first assistant/user
    # exchange), request_3 is a from-scratch sequence. Turnstile renders it
    # incrementally so assistant2's reasoning survives, while a stateless sglang
    # render strips it because it now precedes the latest user query.
    (
        "window_drop_preserves_thinking",
        "request_3",
    ): PromptTextMismatch(
        reason="incremental from-scratch render preserves Qwen3 historical reasoning after a window drop",
        turnstile_prompt="""<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant
<think>
four times ten
</think>

It is 40.<|im_end|>
<|im_start|>user
Now subtract 5.<|im_end|>
<|im_start|>assistant
""",
        sglang_prompt="""<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant
It is 40.<|im_end|>
<|im_start|>user
Now subtract 5.<|im_end|>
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
    # Stateful multi-turn replay: GLM-4.5 emits a full <think> reasoning block
    # in turn 1. Turnstile replays turn 1's exact generated output tokens
    # (reasoning included) when rendering turn 2, whereas SGLang's stateless
    # template re-renders the historical assistant message with an empty
    # <think></think> (reasoning stripped) and a single <|observation|>.
    (
        "glm45_multiturn_tool_call",
        "request_2",
    ): PromptTextMismatch(
        reason="stateful GLM replay preserves the turn-1 reasoning + generated tool-call tokens",
        turnstile_prompt='[gMASK]<sop><|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{"type": "function", "function": {"description": "Get the current weather for a location.", "name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City name"}, "days": {"type": "number", "description": "Forecast horizon in days"}}, "required": ["location"]}, "strict": false}}\n{"type": "function", "function": {"description": "Add two numbers", "name": "add", "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}, "strict": false}}\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call><|user|>\nUse the add tool to add 2 and 3.<|assistant|>\n<think>The user is asking me to use the add tool to add 2 and 3. I have access to a function called "add" that takes two parameters "a" and "b", both of which are numbers. The user has provided the values 2 and 3, so I have all the required parameters to make this function call.</think>\nI\'ll use the add tool to add 2 and 3 for you.\n<tool_call>add\n<arg_key>a</arg_key>\n<arg_value>2</arg_value>\n<arg_key>b</arg_key>\n<arg_value>3</arg_value>\n</tool_call><|observation|><|observation|>\n<tool_response>\n5\n</tool_response><|user|>\nNow add 10 to that result using the add tool.<|assistant|>',
        sglang_prompt='[gMASK]<sop><|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{"type": "function", "function": {"description": "Get the current weather for a location.", "name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string", "description": "City name"}, "days": {"type": "number", "description": "Forecast horizon in days"}}, "required": ["location"]}, "strict": false}}\n{"type": "function", "function": {"description": "Add two numbers", "name": "add", "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}, "strict": false}}\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call><|user|>\nUse the add tool to add 2 and 3.<|assistant|>\n<think></think>\nI\'ll use the add tool to add 2 and 3 for you.\n<tool_call>add\n<arg_key>a</arg_key>\n<arg_value>2</arg_value>\n<arg_key>b</arg_key>\n<arg_value>3</arg_value>\n</tool_call><|observation|>\n<tool_response>\n5\n</tool_response><|user|>\nNow add 10 to that result using the add tool.<|assistant|>',
    ),
    # Turnstile statefully replays the exact generated output tokens from
    # request_1. Stateless sglang renders the stripped assistant content and
    # the structured tool_calls field, which duplicates the tool call.
    (
        "tool_call_content_and_tool_calls_duplication",
        "request_2",
    ): PromptTextMismatch(
        reason="stateful replay preserves raw prior output tokens before stripped tool-call content",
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
        pytest.skip("multimodal fixtures are checked by exact sglang processor token parity")

    if error := _render_failure_message(_render_fixture(case_name, request_name)):
        pytest.fail(error)


def test_multimodal_input_tokens_match_sglang_processor(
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
    processor = get_full_processor(MODEL_CONFIGS[alias])
    actual_tokens = multimodal_input_tokens_with_sglang(request, processor)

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
