"""Preprocessing that sglang applies before calling apply_chat_template.

Tool normalization uses pydantic model_dump() — the same mechanism sglang uses
internally (via its ChatCompletionToolParam pydantic model). Message transforms
are minimal: flatten content arrays and parse JSON-string arguments to dicts.

Sources:
- Content flattening: sglang/srt/parser/jinja_template_utils.py lines 214-227
  (process_content_for_template_format, "string" format branch)
- Argument parsing: sglang/srt/entrypoints/openai/serving_chat.py lines 458-469
  (orjson.loads on tool_call arguments, with comment citing HF maintainers)
- Tool normalization: sglang uses pydantic model_dump() on ChatCompletionToolParam
  which produces keys in field-declaration order (description, name, parameters, strict)

Why HF's apply_chat_template doesn't handle this natively:
- Content arrays: Qwen's template does `message.content + '<|im_end|>'` which
  raises TypeError if content is a list. The template expects a plain string.
- String arguments: The template does `tool_call.arguments | tojson` which
  double-encodes a string argument as `"{\\"a\\": 1}"` instead of `{"a": 1}`.
  HF maintainers confirm templates expect arguments as dicts (see sglang comment
  at serving_chat.py:453-457).
"""

import json
from copy import deepcopy
from typing import Any, Optional

from pydantic import BaseModel


class _FunctionDef(BaseModel):
    description: Optional[str] = None
    name: str
    parameters: Optional[dict[str, Any]] = None
    strict: bool = False


class _ToolParam(BaseModel):
    type: str
    function: _FunctionDef


def normalize_tools_for_template(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize tools via pydantic model_dump(), matching sglang's behavior."""
    return [_ToolParam(**tool).model_dump() for tool in tools]


def prepare_messages_for_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten content arrays and parse tool_call arguments to dicts.

    Mirrors sglang's two-stage preprocessing:
    1. process_content_for_template_format() — jinja_template_utils.py:214-227
    2. orjson.loads(arguments) — serving_chat.py:458-469
    """
    messages = deepcopy(messages)
    for msg in messages:
        if isinstance(msg.get("content"), list):
            msg["content"] = "".join(
                part["text"] for part in msg["content"]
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
