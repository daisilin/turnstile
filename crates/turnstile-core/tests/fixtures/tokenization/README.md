# Tokenization Fixtures

Each subdirectory is an ordered chat-completion fixture case. A case drives
real Turnstile HTTP handling against a mocked sglang backend, then compares the
recorded training output.

## Directory structure

```
<case>/
  request_1.json       # request/expected-token/expected-response envelope
  request_1.txt        # decode(input_tokens ++ output_tokens)
  request_2.json       # optional next turn in the same group
  request_2.txt
  training.json        # expected /group/<case>/v1/training/sequences response
```

## Request envelope

```
{
  "request": { "...OpenAI chat completion request..." },
  "input_tokens": [1, 2, 3],
  "output_tokens": [4, 5],
  "output_logprobs": [-0.1, -0.2],
  "response": { "...expected Turnstile chat completion response..." }
}
```

The fixture test sends each `request_N.json` in numeric order. The mocked
backend asserts that Turnstile sent exactly `input_tokens`, responds with
`output_tokens` and `output_logprobs`, then the test compares Turnstile's chat
completion response to `response`.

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

## Regenerating fixtures

Use the standalone Rust regeneration binary against a real sglang backend:

```
BACKEND_URL=http://localhost:30000 make regenerate-tokenization-fixtures
```

The binary updates request envelopes, `request_N.txt`, and `training.json` from
the actual backend output. Set `CASE=<case>` to regenerate one case.
