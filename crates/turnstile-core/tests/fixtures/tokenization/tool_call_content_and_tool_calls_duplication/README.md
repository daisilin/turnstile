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
   The `input_tokens` show the fixed stateful replay path: the assistant output
   from `request_1` is replayed from stored tokens, then the tool response and
   follow-up user suffix are appended.

## Bug: prefix consistency violation

The regression this fixture guards against is sequence 1 tokens not being a
prefix of sequence 2 tokens. The bad behavior matched only the shared
system/user prompt, missed the assistant-output prefix, then full re-rendered
the request history. Token divergence occurred at the end of the assistant turn
where sequence 1 had `<|im_end|>` but sequence 2 had an extra
`\n<tool_call>\n...` before closing.

```
seq1: ...find /testbed -name c_cpp.py"}}\n</tool_call><|im_end|>
seq2: ...find /testbed -name c_cpp.py"}}\n</tool_call>\n<tool_call>\n{"name": "bash", ...
```

The expected `training.json` documents the fixed behavior:

```
sequence 1: [request_1 input, request_1 output, request_2 suffix input, request_2 output]
```

## Root cause

Strands yields both a text content delta (with `<tool_call>` XML) and separate
structured toolUse blocks from the same model output. When this message is sent
back as history in the next request, the chat template serializes both, doubling
the tool call.

Observed in production: gaudy_perp W&B run `4e37y3xo`, rows 212→213 and
224→225.
