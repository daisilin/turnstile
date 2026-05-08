This fixture is a copy of `multi_turn_two_requests` with one backend metadata
change: `request_2.json` has `sglang_response.meta_info.weight_version` set to
`"2"` while `request_1.json` keeps the default version.

The OpenAI-facing responses and expected training sequence are otherwise the
same shape as the original two-turn fixture.
