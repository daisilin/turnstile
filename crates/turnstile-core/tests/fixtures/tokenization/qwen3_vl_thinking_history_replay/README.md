# Qwen3-VL Thinking History Replay

This fixture covers a two-turn `Qwen/Qwen3-VL-32B-Thinking` conversation where
the first assistant response contains a reasoning span.

`request_2` intentionally differs from a stateless full-history chat-template
render. Qwen3-VL Thinking strips historical reasoning content when rendering the
full message list from scratch, but Turnstile statefully replays the exact
assistant output tokens from `request_1` and only renders/tokenizes the new
suffix. The Python prompt-parity test blacklists `request_2` to pin that
expected mismatch.

`training.json` expects one merged training sequence:

- request 1 prompt tokens, loss masked
- request 1 assistant output tokens, loss enabled
- request 2 suffix prompt tokens, loss masked
- request 2 assistant output tokens, loss enabled
