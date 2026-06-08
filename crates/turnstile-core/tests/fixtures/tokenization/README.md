# Tokenization Fixtures

Each subdirectory is an ordered chat-completion fixture case. A case drives
real Turnstile HTTP handling against a mocked sglang backend, then compares the
recorded training output.

## Directory structure

```
<case>/
  settings.json        # optional fixture settings
  request_1.json       # request/expected-token/expected-response envelope
  request_1.txt        # decode(input_tokens ++ sglang_response.output_ids)
  request_2.json       # optional next turn in the same group
  request_2.txt
  training.json        # expected /group/<case>/v1/training/sequences response
```

## Request envelope

```
{
  "request": { "...OpenAI chat completion request..." },
  "response": { "...expected Turnstile chat completion response..." },
  "input_tokens": [1, 2, 3],
  "sglang_response": {
    "text": "...backend text...",
    "output_ids": [4, 5],
    "meta_info": {
      "weight_version": "default",
      "output_token_logprobs": [[-0.1, 4, null], [-0.2, 5, null]],
      "routed_experts": "..." // optional, when routed-expert capture is enabled
    }
  }
}
```

The fixture test sends each `request_N.json` in numeric order. The mocked
backend asserts that Turnstile sent exactly `input_tokens`, responds with
the full `sglang_response`, then the test compares Turnstile's chat completion
response to `response`.

`sglang_response.meta_info.weight_version` is recorded in `training.json` as
`weight_versions`, a compact list of `[token_offset, version]` entries. The
offset is the start of the turn in the flattened training sequence.

## Settings

`settings.json` is optional. Missing settings default to off:

```
{
  "return_routed_experts": true,
  "response_parser": "qwen_sglang"
}
```

When `return_routed_experts` is true, the regenerator sends
`return_routed_experts: true` to sglang and records the returned
`meta_info.routed_experts` string inside `sglang_response`. The fixture replay
test also starts Turnstile with routed-expert capture enabled for that case and
expects the recorded routed experts in `training.json`.

`response_parser` defaults to `qwen_permissive`, which preserves Turnstile's
legacy liberal Qwen parser. Set it to `qwen_sglang` for cases whose expected
responses are generated from SGLang's Qwen non-stream response parser. A fixture
case has one parser mode for all requests because parsed assistant output is
also the conversation replay and training representation.

After all requests in a case finish, the test calls
`/group/<case>/v1/training/sequences` and compares the body to `training.json`.
Multi-turn cases should include `request_1.json`, `request_2.json`, and so on
with no gaps. The regenerator processes those turns in numeric order and writes
one `training.json` for the whole case.

Fixture responses use deterministic metadata:

```
id:      turnstile-fixture-<case>-<N>
created: 1700000000
```

Streaming requests are intentionally not supported by this fixture system.

## Fixture tooling

Use the standalone Rust fixture CLI for creation, validation, and regeneration.
The CLI shares fixture discovery and JSON handling with the Rust replay test.

Create a new case from a raw OpenAI chat-completion request JSON:

```
CASE=<case> FROM=/path/to/request.json make new-tokenization-fixture
```

The new case starts with `request_1.json`; run regeneration before committing it.

Validate existing fixture shape without hitting sglang:

```
make validate-tokenization-fixtures
```

Regenerate fixtures against a real sglang backend:

```
BACKEND_URL=http://localhost:30000 make regenerate-tokenization-fixtures
```

The CLI updates request envelopes, `request_N.txt`, and `training.json` from the
actual backend output. Set `CASE=<case>` to validate or regenerate one case. For
cases that use a non-default backend, set `BACKEND_URL_<MODEL_ALIAS>`; for
example, `BACKEND_URL_QWEN1_5_MOE_A2_7B_CHAT=http://localhost:30000`.
