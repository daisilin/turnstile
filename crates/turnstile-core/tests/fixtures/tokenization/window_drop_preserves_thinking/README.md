# Window Drop Preserves Thinking

Hand-authored regression fixture for a `Qwen/Qwen3-0.6B` (text thinking model)
conversation where an orchestrator slides its context window mid-episode.
`response_parser` is `qwen_sglang`, which keeps `<think>...</think>` reasoning in
the stored assistant content.

The conversation alternates genuine user/assistant turns:

1. `request_1` — `[system, user]` → assistant answers with a reasoning span.
2. `request_2` — full history `[system, user, assistant1, user]` → prefix hit.
   Turnstile replays request_1's stored output tokens verbatim, so assistant1's
   reasoning is preserved.
3. `request_3` — the orchestrator drops the first assistant/user exchange,
   keeping the system prompt and opening user query:
   `[system, user, assistant2, user]`. This no longer shares the stored root
   prefix, so it is not a replayable continuation.

The Qwen3 chat template strips `<think>` reasoning from every assistant message
that precedes the latest genuine user query. A stateless full-history render of
request_3 therefore strips `assistant2`'s reasoning — even though that reasoning
was generated as the live turn in request_2 and was preserved there.

This fixture pins the **desired** behavior: building a from-scratch sequence
should still render incrementally (one message at a time) so each historical
assistant turn keeps the reasoning it was generated with. `request_3.txt` and
`training.json` therefore show `assistant2`'s `<think>` span intact.

Turnstile renders new sequences one message at a time, so each historical
assistant turn is rendered in trailing position and keeps the reasoning it was
generated with. `request_3` therefore builds a 55-token CoT-preserving backend
input rather than the 47-token wholesale render that strips it.

`training.json` has two sequences:

- sequence 1: request_1 + request_2 merged (prefix-append path), reasoning
  preserved across both assistant turns.
- sequence 2: the windowed request_3, branching off the shared `[system, user1]`
  root, with assistant2's historical reasoning preserved.

The Python prompt-parity test (`tests/tokenization/test_input_tokens.py`)
blacklists `request_2` and `request_3`: both intentionally diverge from a
stateless sglang render because Turnstile preserves historical reasoning that the
stateless template strips.

**Do not regenerate this case** with `regenerate_tokenization_fixtures`: that tool
uses the stateless single-pass render and would overwrite these hand-authored
CoT-preserving tokens with stripped ones. The expected tokens were produced by the
live one-at-a-time render pipeline.
