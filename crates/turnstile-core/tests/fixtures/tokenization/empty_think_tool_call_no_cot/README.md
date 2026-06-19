# Empty Think Tool Call (No CoT)

Hand-authored fixture pinning **accepted** behavior, not a bug.

A `Qwen/Qwen3-0.6B` (thinking model) request whose history contains an assistant
turn that is a tool call with **no reasoning** (`content: null`, only
`tool_calls`). The request is rendered from scratch (no prefix match), so
Turnstile's one-at-a-time renderer appends each message in trailing position.

For that interior tool-call turn the Qwen3 template emits a benign empty
`<think>\n</think>` block before the tool call — because the message is momentarily
the final turn in the per-message render, and the template wraps the final
assistant turn in a `<think>` block even when there is no reasoning. A stateless
single-pass render (where the turn is genuinely interior) omits it.

This empty block is left as-is, deliberately:

- It only ever appears in masked context (a historical turn), never in a trainable
  target — the trainable tokens come from the backend's sampled output.
- On a cache miss the same prompt is what Turnstile sends to the backend and what
  it stores, so the rollout and training contexts stay consistent within the
  sequence.
- It is four structural tokens of a shape the model already produces (it is what
  the template emits as the generation scaffold when thinking is disabled).

The Python prompt-parity test (`tests/tokenization/test_input_tokens.py`)
blacklists `request_1`: it intentionally diverges from a stateless sglang render
because of this empty block.

**Do not regenerate this case** with `regenerate_tokenization_fixtures`: that tool
uses the stateless single-pass render, which omits the empty block. These tokens
were produced by the live one-at-a-time render pipeline.
