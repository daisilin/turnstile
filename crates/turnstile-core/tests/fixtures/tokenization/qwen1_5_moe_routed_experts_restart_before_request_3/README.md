# Qwen1.5 MoE Routed Experts, Restart Before Request 3

This fixture mirrors `qwen1_5_moe_routed_experts_three_turns`, but captures the
third request after restarting SGLang.

Capture sequence:

1. Start SGLang with `--enable-return-routed-experts`.
2. Capture `request_1.json`.
3. Capture `request_2.json` against the same SGLang process.
4. Restart SGLang.
5. Capture `request_3.json` against the fresh SGLang process.

The intended router-data shape is:

- `request_1.routed_experts` is a byte-prefix of `request_2.routed_experts`.
- `request_2.routed_experts` is not a byte-prefix of `request_3.routed_experts`.
- `training.json` stores the current Turnstile behavior: the collapsed token
  sequence with the latest request's full routed-experts payload.

This captures the cold-cache case where SGLang recomputes the prefix routing
for request 3 instead of replaying the exact routed-expert trace observed in
requests 1 and 2.
