Documents the prefix-consistency bug when the client sends assistant messages
with both `content` (raw text containing inline `<tool_call>` XML) and
`tool_calls` (structured function calls parsed from the same text).

The Qwen chat template renders both representations, duplicating the tool call
in the prompt for the next turn and breaking the prefix invariant between
adjacent training sequences.

## Requests

1. `request_1`: user asks to find a file → assistant responds with
   `<think>...</think>\n<tool_call>...</tool_call>`.

2. `request_2`: full history including the assistant message with both
   `content` and `tool_calls`, tool result, and a follow-up user message.
   The `input_tokens` show the BUGGY full re-render where the assistant turn
   contains two `<tool_call>` blocks (one from content, one from tool_calls).

## Bug: prefix consistency violation

Sequence 1 tokens are NOT a prefix of sequence 2 tokens. Turnstile matches the
shared system/user prompt, but misses the assistant-output prefix and exports two
training sequences for this rollout. The token divergence occurs at the end of
the assistant turn where sequence 1 has `<|im_end|>` but sequence 2 has an extra
`\n<tool_call>\n...` before closing.

```
seq1: ...find /testbed -name c_cpp.py"}}\n</tool_call><|im_end|>
seq2: ...find /testbed -name c_cpp.py"}}\n</tool_call>\n<tool_call>\n{"name": "bash", ...
```

The expected `training.json` documents the current behavior:

```
sequence 1: [request_1 input, request_1 output]
sequence 2: [shared request_1 input, duplicated request_2 suffix input, request_2 output]
```

## Root cause

Strands yields both a text content delta (with `<tool_call>` XML) and separate
structured toolUse blocks from the same model output. When this message is sent
back as history in the next request, the chat template serializes both, doubling
the tool call.

Observed in production: gaudy_perp W&B run `4e37y3xo`, rows 212→213 and
224→225.
