# Qwen3 Thinking Without Tools

This fixture covers a plain text-only Qwen3 response that contains a
`<think>...</think>` reasoning span but no tool calls.

The default `qwen_permissive` parser should strip the thinking span from the
OpenAI-facing assistant message even when no tool calls are parsed. The raw
output tokens still remain in `training.json`.
