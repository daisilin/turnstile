# Tokenization Fixtures

Each subdirectory is a test case with a `request.json` (OpenAI chat completion
request) and per-model subdirectories containing token fixtures.

## Directory structure

```
<case>/
  request.json          # shared input request
  followups.json        # optional multi-turn follow-up messages
  <model_alias>/
    tokens.json         # {"input_tokens": [...], "output_tokens": [...]}
    decoded.txt         # human-readable decode(input_tokens ++ output_tokens)
    response.json       # expected chat completion response
```

## How the tests work

`tokenization_fixtures` renders each request through turnstile's pipeline
(serialize_request_for_template -> render_and_tokenize) and diffs the input
token IDs against the fixture. It also verifies that `decoded.txt` matches
`decode(input_tokens ++ output_tokens)`.

`tokenization_followup_prefix_fixtures` verifies a multi-turn invariant: if
request x produces response y, then a follow-up request built as
x.messages + y.choices[0].message + followups.json append_messages must render
tokens whose prefix is x's input tokens plus y's output tokens.

`response_fixtures` verifies that `response.json` matches what
`chat::build_response` produces from the fixture's output tokens.

## Adding a new case

Drop a new directory with `request.json`, then run:

```
BACKEND_URL_QWEN2_5_0_5B_INSTRUCT=http://localhost:30000 \
cargo test -p turnstile-core regenerate_tokenization_fixtures -- --ignored --nocapture
```

Each model uses `$BACKEND_URL_<ALIAS>` (uppercased alias), defaulting to
http://localhost:30000 if unset.

## Regenerating fixtures

`regenerate_tokenization_fixtures` queries sglang's `/tokenize` for
authoritative input token IDs, runs `/generate` for output tokens, and
decodes the combined sequence for `decoded.txt`. Requires sglang running
for each model.

`regenerate_response_fixtures` rebuilds `response.json` from existing token
fixtures using `chat::build_response`. Does not require sglang.
