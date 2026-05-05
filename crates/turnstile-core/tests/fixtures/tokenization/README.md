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

## Adding a new test fixture

1. **Add a `request.json`** — create a new case directory, or pick an existing
   case that doesn't yet have a subdirectory for your model.

2. **Generate input tokens** — run the Python tokenization test to verify input
   tokens via the canonical HuggingFace tokenizer (the source of truth):
   ```
   make test-tokenization
   ```

3. **Verify Rust matches Python** — the Rust `tokenization_fixtures` test uses
   the same fixtures. Run it to confirm the Rust pipeline agrees:
   ```
   cargo test -p turnstile-core tokenization_fixtures -- --nocapture
   ```

4. **Record output tokens from sglang** — start sglang for your model, then run
   the ignored regeneration test to call `/generate` and record output tokens:
   ```
   BACKEND_URL_QWEN2_5_0_5B_INSTRUCT=http://localhost:30000 \
   cargo test -p turnstile-core regenerate_tokenization_fixtures -- --ignored --nocapture
   ```
   Each model uses `$BACKEND_URL_<ALIAS>` (uppercased alias), defaulting to
   http://localhost:30000 if unset.

5. **Add followups** — add (or use existing) `followups.json` to test multi-turn
   prefix invariant. Run `tokenization_followup_prefix_fixtures` to verify.

6. **Done!** All three test suites (Python input tokens, Rust input tokens, Rust
   followup prefix) should pass.

## Regenerating fixtures

`regenerate_tokenization_fixtures` runs `/generate` for output tokens and
decodes the combined sequence for `decoded.txt`. Requires sglang running
for each model.

`regenerate_response_fixtures` rebuilds `response.json` from existing token
fixtures using `chat::build_response`. Does not require sglang.
