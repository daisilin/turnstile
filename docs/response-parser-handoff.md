# Response Parser Handoff Plan

## Goal

Add an explicit response parser configuration to Turnstile so we can support:

- `qwen_permissive`: current Turnstile behavior, intentionally liberal.
- `qwen_sglang`: exact SGLang-compatible Qwen non-stream response parsing, validated by SGLang oracle parity tests.

The motivating issue is that Turnstile currently parses decoded SGLang generations with a Qwen-specific permissive parser that is not what SGLang itself does when it converts raw generation output into an OpenAI Chat Completions response. The new `qwen_sglang` mode should make a client unable to distinguish Turnstile from direct SGLang for the supported non-stream response parsing behavior, except for explicitly out-of-scope/incidental fields.

## Current State

Current parser path:

- SGLang returns raw generation data with `output_ids` and `meta_info`.
- Turnstile decodes `output_ids` locally.
- Turnstile calls `parse_tool_calls(text, state.tool_call_format, seeded)`.
- The same `ToolCallFormat` enum controls both prompt-side model chat quirks and output parsing.

Important files:

- `crates/turnstile-core/src/tool_calls.rs`
  - Defines `ToolCallFormat`.
  - Defines `parse_tool_calls`.
  - Current parser scans for `<tool_call>...</tool_call>`, parses JSON if possible, otherwise emits a `parse_failure` function call.
  - Current parser keeps the full raw decoded text as assistant `content`, including parsed tool-call blocks.
- `crates/turnstile-core/src/chat.rs`
  - Uses `ToolCallFormat` for prompt normalization and response parsing.
  - Builds final Chat Completions responses from `ParsedOutput`.
- `crates/turnstile-core/src/fixture_support.rs`
  - Generates expected fixture responses using Turnstile’s current Rust parser.
- `tests/tokenization/test_response_tokens.py`
  - Already calls SGLang `_build_chat_response(...)` and compares normalized SGLang output to fixture responses.
  - Current mismatch blacklist documents divergences between Turnstile permissive behavior and SGLang behavior.

## Naming Decisions

### Rename `ToolCallFormat` Concept To `ModelChatFormat`

`ToolCallFormat` is too narrow. It is not only about tools. It controls model-family chat syntax/rendering behavior, including:

- OpenAI messages/tool calls -> model prompt/history shape.
- Qwen/Qwen3 template quirks.
- Thinking marker handling for prompt/history.
- Conversation replay compatibility.

Use:

```rust
enum ModelChatFormat {
    Qwen,
    Qwen3,
}
```

`ModelChatFormat` remains inferred from the model/chat template. It is not a user-facing config in this phase.

Current inference is done by `tool_call_format_for_model(model, template)`. Rename this to something like:

```rust
fn model_chat_format_for_model(model: &str, template: &str) -> ModelChatFormat
```

### Add `ResponseParser`

Add a separate output parser concept:

```rust
enum ResponseParser {
    QwenPermissive,
    QwenSglang,
}
```

Config strings:

```text
qwen_permissive
qwen_sglang
```

Default:

```text
qwen_permissive
```

Semantics:

- `qwen_permissive`
  - Current Turnstile behavior.
  - Liberal/best-effort parsing.
  - Emits `parse_failure` tool calls for malformed tool-call JSON.
  - Keeps raw decoded text, including `<tool_call>` blocks, in assistant `content`.
- `qwen_sglang`
  - Exact SGLang Qwen non-stream parser behavior, targeting pinned SGLang `0.5.10.post1`.
  - Skips malformed tool-call JSON blocks.
  - Removes parsed tool-call blocks from assistant `content`.
  - Uses request context such as `tools` and `tool_choice` to decide whether SGLang would parse tool calls.

## Config Decisions

`ResponseParser` must be configurable like other Turnstile configs.

### Runtime Config

Add `response_parser` to:

- `ServerConfig`
- `AppState`
- Python binding constructor
- type stubs
- README/docs

Environment variable:

```text
TURNSTILE_RESPONSE_PARSER=qwen_permissive
TURNSTILE_RESPONSE_PARSER=qwen_sglang
```

Python API:

```python
turnstile.Proxy(..., response_parser="qwen_sglang")
```

Invalid values should fail fast with a clear error.

### Fixture Config

Add to `FixtureSettings`:

```rust
pub response_parser: ResponseParser
```

`FixtureSettings` already has `#[serde(default, deny_unknown_fields)]`, so implement defaults/deserialization for `ResponseParser`.

Fixture `settings.json` example:

```json
{
  "response_parser": "qwen_sglang"
}
```

Missing `response_parser` defaults to `qwen_permissive`.

One fixture folder has one `settings.json` and therefore one `ResponseParser` for the whole case. This is intentional because response parsing affects conversation state, replay, and training output.

## Scope Decisions

### `ResponseParser` Is Conversation-Level Behavior

`response_parser` affects:

- HTTP Chat Completions response construction.
- Stored normalized assistant output.
- Multi-turn conversation replay/matching.
- Training sequence output.
- Fixture expected `response`.
- Fixture `training.json`.

Reason: parsed assistant output is the canonical representation of what the assistant turn meant. If HTTP response uses SGLang-style content but stored training/replay state uses permissive content, Turnstile silently forks semantics.

### First Scope Is Non-Stream Final Response Parsing

Implement exact SGLang non-stream Qwen response parsing first.

Streaming remains synthesized from the already-parsed final output.

Reasons:

- Turnstile currently receives one final `/generate` result from SGLang and synthesizes streaming chunks.
- Existing fixture system does not support streaming requests.
- SGLang streaming parser has separate incremental state and should be a later, distinct project if needed.

### Reasoning Separation Out Of Scope

SGLang has request extension fields such as:

```python
separate_reasoning: bool = True
stream_reasoning: bool = True
```

However, reasoning extraction only applies if SGLang server also has a `reasoning_parser` configured and request `separate_reasoning` is true.

Out of scope for this phase:

- Supporting `separate_reasoning` request extension.
- Supporting `stream_reasoning`.
- Emitting `reasoning_content`.
- Configuring/implementing SGLang `reasoning_parser`.

For this phase, `<think>...</think>` is treated as normal content except where SGLang’s Qwen tool-call parser itself leaves/removes content around tool calls.

### Tool Call IDs Out Of Scope

Exact SGLang tool-call ID parity is out of scope.

Parity tests should normalize IDs to a placeholder, as they do today.

Reasons:

- Current Turnstile fixture mode uses deterministic seeded IDs.
- Exact SGLang ID generation requires additional history/counting behavior.
- Parser semantics do not depend on exact ID strings.

### Non-Stream `tool_calls[].index` Out Of Scope

SGLang may include `message.tool_calls[].index` in non-stream responses.

Turnstile should not emit that field in this phase.

Parity tests should normalize it away.

Reasons:

- Minimizes response model changes.
- Keeps current OpenAI-compatible response structs.
- `index` is mainly needed for streaming deltas.

## SGLang `qwen_sglang` Semantics To Match

Target SGLang version:

```text
sglang==0.5.10.post1
```

Treat that pinned version as the compatibility contract. If SGLang is upgraded later, run parity tests and intentionally update Rust behavior/fixtures.

### SGLang Non-Stream Response Flow

SGLang `_build_chat_response(...)` does:

1. Reads `text = ret_item["text"]`.
2. Optionally parses reasoning, out of scope here.
3. Parses tool calls only if:

```text
request.tool_choice != "none"
AND request.tools exists
AND self.tool_call_parser is configured
```

4. For Qwen tool call parsing, uses `FunctionCallParser(tools, "qwen")`.
5. Converts parsed calls to OpenAI-style `tool_calls`.
6. If tool calls exist and finish reason was `stop`, changes finish reason to `tool_calls`.

### SGLang Qwen Detector Behavior

SGLang Qwen detector in `qwen25_detector.py` uses exact markers:

```python
bot_token = "<tool_call>\n"
eot_token = "\n</tool_call>"
```

Non-stream behavior:

- If `"<tool_call>\n"` does not appear, no tool call parsing.
- `normal_text = text before first bot_token, stripped`.
- Extracts complete blocks with regex equivalent to:

```text
<tool_call>\n(.*?)\n</tool_call>
```

- For each block:
  - `json.loads(match.strip())`.
  - Valid JSON blocks become tool calls.
  - Malformed JSON blocks are skipped.
- If no valid calls are parsed, original full text remains content.
- If valid calls are parsed, returned content is only `normal_text`.
- Text after the first tool-call block is not preserved as assistant content.
- Parsed calls accept `arguments` or `parameters`.
- Tool arguments are serialized as compact JSON strings.

Important: implement exact lexical behavior for `qwen_sglang`, not a whitespace-tolerant approximation.

Examples of exact behavior:

- `<tool_call>{"name": ...}</tool_call>` without required newlines is not parsed.
- `<tool_call>\n{...}</tool_call>` missing newline before close is not parsed.
- Invalid JSON blocks are skipped, not converted to `parse_failure`.
- Tool-call-looking output remains content if request has no tools or `tool_choice == "none"`.

## Parser API Shape

Current parser is roughly:

```rust
parse_tool_calls(text: &str, format: ModelChatFormat, seeded: bool) -> ParsedOutput
```

New parser should receive response parser mode and request context.

Suggested context:

```rust
pub(crate) struct ResponseParseContext<'a> {
    pub(crate) response_parser: ResponseParser,
    pub(crate) model_chat_format: ModelChatFormat,
    pub(crate) tools: Option<&'a [ChatCompletionTool]>,
    pub(crate) tool_choice: Option<&'a ChatCompletionToolChoiceOption>,
    pub(crate) history_tool_calls_count: usize,
    pub(crate) seeded: bool,
}
```

The first implementation may not need every field, but pass request context now to avoid a later refactor.

Behavior:

- `QwenPermissive` can ignore `tools` and `tool_choice` to preserve current behavior.
- `QwenSglang` must use `tools` and `tool_choice` gating to match SGLang.

Check async-openai request types for exact names. It may store `tool_choice` as an optional enum while SGLang default effectively behaves like not `"none"`.

## Fixture Strategy

Use one fixture folder per response parser mode.

Duplicate fixture folders as needed to test the same raw generation under different parser modes.

Example:

```text
tests/fixtures/tokenization/qwen_permissive_valid_tool_call/
  request_1.json
  request_1.txt
  training.json

tests/fixtures/tokenization/qwen_sglang_valid_tool_call/
  settings.json      # {"response_parser": "qwen_sglang"}
  request_1.json
  request_1.txt
  training.json
```

Do not build a matrix inside one fixture folder. Parser mode is case-level because it changes stored conversation semantics.

## Initial `qwen_sglang` Fixture Coverage

Start targeted, not full matrix duplication.

Recommended initial cases:

1. Plain assistant text with no tools.
2. Valid single tool call.
3. Valid tool call with leading `<think>...</think>` content.
4. Multiple valid tool calls.
5. Malformed tool-call JSON block; SGLang skips call.
6. Tool-call-looking text with `tool_choice: "none"`; remains content.
7. Tool-call-looking text with no `tools`; remains content.
8. Tool call using `parameters` instead of `arguments`.
9. Text after first tool-call block, to pin SGLang’s behavior.

For `qwen_sglang` fixture folders:

- No SGLang parity blacklist entries are allowed.
- If parity fails, fix Turnstile or the fixture.

The mismatch blacklist remains only for `qwen_permissive` cases that intentionally preserve non-SGLang/current behavior.

## SGLang Oracle Fixture Generation

`qwen_sglang` fixture responses must be generated from SGLang, not Turnstile.

Reason: the fixtures should be oracle-first, not circularly generated by the Rust implementation being tested.

### Tooling Decision

Add a Python oracle response generator under `tests/tokenization`, reusing the existing SGLang import shim and fixture discovery.

Suggested command:

```sh
cd tests/tokenization
uv run --group test python regenerate_sglang_responses.py --case qwen_sglang_valid_tool_call
```

Behavior:

1. Load fixture case.
2. Refuse to run unless `settings.response_parser == "qwen_sglang"`.
3. Load each `request_N.json`.
4. Decode `sglang_response.output_ids` using the fixture model processor, same as `test_response_tokens.py`.
5. Inject decoded text as `sglang_response["text"]`.
6. Inject stable response ID via `sglang_response["meta_info"]["id"]`.
7. Call SGLang `OpenAIServingChat._build_chat_response(...)`.
8. Normalize only explicitly out-of-contract/incidental fields.
9. Write `fixture["response"]`.

Keep this Python generator thin. Do not reimplement parser logic in Python. It should mostly call SGLang and serialize results.

### Minimal Normalization

Normalize only fields we deliberately exclude from the contract:

- `metadata`
- `sglext`
- `logprobs`, unless future Turnstile logprob responses are in scope.
- `matched_stop`
- `message.reasoning_content`
- non-stream `tool_calls[].index`
- tool call IDs in parity tests; fixture writer may keep deterministic Turnstile IDs if easier.

Do not normalize semantic behavior:

- `message.content`, including present vs absent.
- `message.tool_calls`, including present vs absent.
- tool function names.
- tool function arguments.
- `finish_reason`.
- usage counts.

## Test Strategy

### Rust Tests

Rust fixture replay tests should:

- Load `FixtureSettings.response_parser`.
- Start fixture Turnstile state with that parser.
- Ensure fixture HTTP response matches fixture `response`.
- Ensure training output matches `training.json`.
- Ensure conversation replay uses the same parser mode.

Add focused Rust unit tests for:

- `ResponseParser` serde/default parsing.
- `qwen_sglang` exact marker requirements.
- malformed JSON skipped.
- `tool_choice: "none"` gating.
- no-tools gating.
- `parameters` alias.

Do not rely only on unit tests for exact parity; Python SGLang parity tests are source of truth.

### Python SGLang Parity Tests

Update `tests/tokenization/test_response_tokens.py` to read fixture `settings.json`.

Behavior:

- If `response_parser == "qwen_sglang"`:
  - No blacklist allowed.
  - SGLang oracle response must match fixture response after minimal normalization.
- If `response_parser == "qwen_permissive"` or missing:
  - Existing known mismatch blacklist may apply.

The test should make it impossible to accidentally add a `qwen_sglang` mismatch to the blacklist.

## Implementation Order

Implement in this order to minimize blast radius:

1. Rename `ToolCallFormat` -> `ModelChatFormat` with no behavior change.
   - Update imports, state fields, fixture support, training, conversation metadata, tests.
   - Keep model/template inference behavior unchanged.
2. Add `ResponseParser::QwenPermissive`.
   - Wire through `ServerConfig`, `AppState`, env config, Python binding, fixture settings.
   - Default to `qwen_permissive`.
   - Still call current parser behavior.
3. Update fixture framework to carry `settings.response_parser`.
   - Ensure current fixtures continue to pass with default missing setting.
4. Add Python SGLang oracle response generator.
   - Restrict to `qwen_sglang` cases.
   - Reuse current `test_response_tokens.py` helper logic where possible.
5. Add targeted `qwen_sglang` fixtures.
   - Generate expected response using SGLang oracle.
   - Expect Rust replay to fail before implementing parser.
6. Implement `ResponseParser::QwenSglang` in Rust.
   - Exact SGLang Qwen non-stream tool-call parsing.
   - Request-context gating by `tools` and `tool_choice`.
   - Skip malformed JSON.
   - Remove parsed tool-call block content as SGLang does.
7. Update Python parity tests.
   - Disallow blacklist for `qwen_sglang`.
   - Keep existing permissive mismatches pinned.
8. Update docs.
   - README runtime config.
   - fixture README `settings.json`.
   - Python type stubs and binding docs.
9. Run validation.
   - Rust unit tests.
   - Rust fixture tests.
   - Python tokenization/parity tests.
   - E2E tests before declaring proxy changes complete, per `AGENTS.md`.

## Open/Deferred Items

Explicitly deferred:

- SGLang `separate_reasoning` / `stream_reasoning` request extensions.
- `reasoning_content` response emission.
- Exact SGLang tool-call ID parity.
- Non-stream `tool_calls[].index` emission.
- SGLang streaming incremental parser parity.
- Full fixture matrix duplication across all existing cases.

Potential future work:

- Add response parsers for other SGLang parser modes beyond Qwen.
- Revisit default parser once `qwen_sglang` has enough coverage and migration path.
- Support exact SGLang extension fields behind a more literal compatibility mode if needed.
