# Multi-Turn Repeated Newline Tokens

This fixture is a copy of `multi_turn_two_requests` with one change: the first
assistant response inserts five newline token IDs (`198`) in the middle of the
message:

```text
Red is one




 primary color.
```

The interesting behavior is in the second request. Turnstile carries prior
assistant output forward as recorded tokens, so the second prompt keeps those
five separate `198` tokens. HuggingFace's Python tokenizer, when given the
decoded text for that same assistant message, encodes the repeated-newline run
as a single token (`14621`) instead.

That makes this case a regression fixture for a subtle multi-turn boundary:
token replay and text retokenization are not equivalent for every byte sequence.
The Rust fixture test should pass because it validates Turnstile's token-level
history behavior. The Python tokenization oracle compares in string-space for
this case: it verifies that the fixture tokens decode to the same prompt text
that HuggingFace renders, without requiring HuggingFace to reproduce the exact
token IDs.
