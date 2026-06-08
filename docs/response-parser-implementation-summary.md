# Response Parser Implementation Summary

## Implemented

- Renamed the model chat-format concept from `ToolCallFormat` to `ModelChatFormat` across core prompt rendering, conversation metadata, fixture support, training, and tests.
- Added `ResponseParser` with `qwen_permissive` as the default and `qwen_sglang` as the SGLang-compatible mode.
- Wired `response_parser` through runtime configuration:
  - `ServerConfig`
  - `AppState`
  - `TURNSTILE_RESPONSE_PARSER`
  - Python `turnstile.Proxy(..., response_parser=...)`
  - Python type stubs and binding docs
- Wired `response_parser` through fixture and replay behavior:
  - `FixtureSettings`
  - fixture response generation
  - conversation matching and metadata
  - training sequence generation
- Implemented `qwen_sglang` Qwen non-stream parsing:
  - Parses only when request tools are present and `tool_choice` is not `none`.
  - Uses exact SGLang markers: `<tool_call>\n` and `\n</tool_call>`.
  - Skips malformed JSON blocks instead of creating `parse_failure`.
  - Removes parsed tool-call blocks from assistant content.
  - Preserves raw content when no valid calls parse.
  - Supports both `arguments` and `parameters`.
  - Skips unknown tool names, matching SGLang's default behavior.
  - Handles `tool_choice="required"` and named function choices via SGLang's JSON-array path.
- Preserved the old permissive parser as `qwen_permissive`:
  - Keeps raw decoded text in assistant content.
  - Emits `parse_failure` for malformed tool-call JSON.
  - Remains the default for existing users and fixtures.
- Updated prompt-side behavior so `tool_choice="none"` omits tools from template rendering.
- Added SGLang oracle fixture tooling:
  - `tests/tokenization/regenerate_sglang_responses.py`
  - Refuses to run unless fixture settings use `qwen_sglang`.
  - Calls SGLang's `_build_chat_response` instead of reimplementing response parsing in Python.
- Added 9 `qwen_sglang` fixture cases:
  - Plain text with no tools.
  - Valid single tool call.
  - Tool call with leading thinking text.
  - Multiple tool calls.
  - Malformed tool-call JSON.
  - Tool-call-looking text with `tool_choice: "none"`.
  - Tool-call-looking text with no tools.
  - `parameters` alias.
  - Text after a parsed tool-call block.
- Updated Python SGLang parity tests so `qwen_sglang` fixtures cannot be placed in the response mismatch blacklist.
- Updated docs:
  - `README.md`
  - `bindings/python/README.md`
  - `bindings/python/turnstile.pyi`
  - `crates/turnstile-core/tests/fixtures/tokenization/README.md`
  - `docs/data-design.md`

## Deviations And Decisions

- Added `tool_choice="required"` and named function-choice handling after reviewing SGLang's `_process_tool_calls` implementation. This was not emphasized in the original checklist, but it is part of SGLang's non-stream tool-call path.
- Kept exact SGLang tool-call IDs out of scope. Fixture and parity paths still normalize or generate deterministic placeholder IDs, as planned.
- Kept non-stream `tool_calls[].index` out of Turnstile responses, as planned. The SGLang oracle and parity normalizers remove it.
- Kept reasoning extraction out of scope. `<think>...</think>` remains ordinary content unless it is part of content before parsed tool calls.
- Kept streaming parser parity out of scope. Streaming still synthesizes chunks from the already-parsed final output.
- Matched SGLang's default unknown-tool behavior by skipping unknown tools. SGLang has an environment flag that can forward unknown tools; that flag is not modeled by this implementation.

## Snags And Issues

- A new serde/default unit test initially failed because the local test-only `Settings` struct used `#[serde(default)]` without deriving `Default`. Fixed by deriving `Default`.
- The shell environment did not have `rg`, so final searches used `git grep`, `grep`, and `find`.
- Rust/e2e linking needed a local ignored `target/libpython/libpython3.9.so` symlink for this machine's Python 3.9 linker setup.
- `maturin develop` emitted a local `patchelf` warning while rebuilding the Python binding. The editable install and tests still passed.
- `uv` regenerated `bindings/python/uv.lock` during Python binding rebuilds; it was removed because it is a generated local artifact for this repo state.
- The e2e runner rewrote `tests/e2e/.turnstile.pid` and created `tests/e2e/.turnstile.log`; both were cleaned/restored after each e2e run.

## Risks And Follow-Up Decision Points

- `qwen_sglang` is intended to match the pinned SGLang behavior in the fixture test environment. If SGLang is upgraded, run the parity suite and intentionally update Rust behavior/fixtures.
- The required/named tool-choice branch is covered by Rust unit tests but does not yet have dedicated SGLang oracle fixtures. Add fixtures if clients rely heavily on those modes.
- Exact SGLang request extensions for reasoning output remain deferred. Adding `reasoning_content` later should be treated as separate response-shape work.
- Streaming incremental parser parity remains deferred. If clients depend on SGLang's exact streaming deltas, this should become a separate compatibility mode or fixture suite.
- The default remains `qwen_permissive`. Switching the default to `qwen_sglang` would be a compatibility decision and should not be bundled with this change.

## Final State

- `qwen_permissive` remains the default behavior for existing callers.
- `qwen_sglang` is available through `TURNSTILE_RESPONSE_PARSER=qwen_sglang`, `ServerConfig.response_parser`, fixture `settings.json`, and Python `turnstile.Proxy(..., response_parser="qwen_sglang")`.
- Existing permissive mismatch cases remain pinned in the Python parity blacklist.
- New `qwen_sglang` fixture cases are not blacklisted and match SGLang after only intentional incidental-field normalization.

## Validation

- `cargo fmt --check`
- `cargo check -p turnstile-core`
- `cargo test -p turnstile-core -- --nocapture`
  - 106 unit tests passed.
  - 23 integration tests passed.
- `cd tests/tokenization && uv run --group test pytest -q`
  - 102 passed, 79 skipped.
- `cd bindings/python && uv run --with maturin --extra test maturin develop`
- `cd bindings/python && uv run --extra test pytest -q`
  - 17 passed.
- `LIBRARY_PATH=target/libpython make e2e`
  - Live SGLang-backed Rust e2e passed.
  - Python e2e passed: 9 passed.
- `git diff --check`
