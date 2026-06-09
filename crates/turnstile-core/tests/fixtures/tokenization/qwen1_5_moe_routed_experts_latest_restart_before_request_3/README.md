# Qwen1.5 MoE Routed Experts, Latest Mode After Restart

This fixture mirrors `qwen1_5_moe_routed_experts_restart_before_request_3`,
but sets `routed_experts_mode` to `latest`.

Capture sequence:

1. Start SGLang with `--enable-return-routed-experts`.
2. Capture `request_1.json`.
3. Capture `request_2.json` against the same SGLang process.
4. Restart SGLang.
5. Capture `request_3.json` against the fresh SGLang process.

The intended router-data shape is:

- `request_1.routed_experts` is a byte-prefix of `request_2.routed_experts`.
- `request_2.routed_experts` is not a byte-prefix of `request_3.routed_experts`.
- `training.json` stores one collapsed sequence whose `routed_experts` is the
  latest full payload from `request_3`.

This covers the cold-cache case where SGLang recomputes prefix routing after a
restart, but Turnstile is configured to keep otherwise-compatible training
sequences collapsed.
