# Data Design

This document describes the current `turnstile-core` data flow. It is meant to
match the code, not an idealized future shape.

<!--
Layout note: keep the forward request path top-to-bottom. The parser path is
shown on the side because decoding generated text is best-effort and not a
canonical inverse of rendering.
-->

```mermaid
flowchart TB
    Req["CreateChatCompletionRequest"]
    MatchFn["normalize_request_for_matching(req)"]
    ReqMessages["req.messages<br/>Vec&lt;ChatCompletionRequestMessage&gt;"]
    ReqTools["req.tools"]
    Norm["NormalizedChatMessages"]
    MatchTools["match tools<br/>Option&lt;serde_json::Value&gt;<br/>raw OAI tool JSON"]
    TemplateTools["template tools<br/>Option&lt;serde_json::Value&gt;<br/>normalize_tools_for_template"]
    Store["ConversationStore<br/>ConversationSegment"]
    TemplateMsgs["template messages<br/>Vec&lt;serde_json::Value&gt;<br/>to_model_input_values + prepare_messages_for_template"]
    Prompt["rendered prompt text"]
    InputIds["input_ids<br/>Vec&lt;u32&gt;"]
    Backend["sglang GenerateRequest"]
    OutputIds["output_ids<br/>Vec&lt;u32&gt;"]
    OutputText["decoded output text"]
    Parsed["ParsedOutput<br/>messages: NormalizedChatMessages<br/>finish_reason: FinishReason"]
    OaiResponse["OpenAI chat response"]
    Training["TrainingSequence"]

    Req --> MatchFn
    MatchFn -- "req.messages" --> ReqMessages
    MatchFn -- "req.tools" --> ReqTools
    ReqMessages -- "NormalizedChatMessages::from_oai" --> Norm
    ReqTools -- "serde_json::to_value" --> MatchTools
    Req -- "tools_for_template" --> TemplateTools
    Norm -- "find_longest_prefix" --> Store
    MatchTools -- "conversation identity" --> Store
    Store -- "matched prefix tokens, if replayable" --> InputIds
    Norm -- "full render<br/>or replay + suffix" --> TemplateMsgs
    TemplateTools --> TemplateMsgs
    TemplateMsgs -- "minijinja chat template" --> Prompt
    Prompt -- "tokenizer.encode" --> InputIds
    InputIds --> Backend
    Backend --> OutputIds
    OutputIds -- "tokenizer.decode" --> OutputText
    OutputText -. "parse_tool_calls<br/>(best effort)" .-> Parsed
    Parsed -- "record_conversation_turn" --> Store
    Parsed -- "assistant_content / assistant_tool_calls" --> OaiResponse
    Store -- "sequences_for_group" --> Training
```

## Core Types

`NormalizedChatMessages` is the model-independent chat representation in
`crates/turnstile-core/src/normalized.rs`. It is used for conversation identity,
conversation storage, parsed assistant output, fixture replay, and training
sequence construction.

`NormalizedChatMessage` stores the role, optional name, normalized text content,
tool calls, tool call id, deprecated function call, and refusal string.

`NormalizedContentPart` currently has only `Text(String)`. Flat string content
and text-part arrays normalize to the same representation. Adjacent text parts
are coalesced.

`NormalizedToolCall` stores tool call ids in the normalized data. Function tool
call arguments are `String`, not `serde_json::Value`; input request arguments
are preserved exactly in the normalized request data.

`ParsedOutput` lives in `tool_calls.rs` and contains:

```rust
pub(crate) struct ParsedOutput {
    pub(crate) messages: NormalizedChatMessages,
    pub(crate) finish_reason: FinishReason,
}
```

There is no `TemplateChatMessages` wrapper in the current code. The renderer
input shape is an unnamed `Vec<serde_json::Value>` produced immediately before
template rendering by `NormalizedChatMessages::to_model_input_values()` and
`prepare_messages_for_template()`.

## Request Normalization

`chat::normalize_request_for_matching()` converts
`CreateChatCompletionRequest.messages` into `NormalizedChatMessages` with
`NormalizedChatMessages::from_oai()`. It also serializes request tools into raw
`serde_json::Value` for matching.

The normalized message rules are deliberately narrower than the full OpenAI
request schema:

- developer, system, user, assistant, tool, and deprecated function roles are
  represented.
- string content and arrays of text content parts normalize to text.
- user `image_url`, `input_audio`, and `file` parts are rejected.
- assistant refusal content parts are rejected.
- tool call ids, function names, and function argument strings are preserved in
  normalized tool calls.
- custom tool calls keep their `name` and `input` strings.

Replay matching is done on `NormalizedChatMessages`, not on renderer JSON and
not on rendered tokens.

## Template Input

Renderer input is model specific and is derived after matching. The current path
is:

1. `NormalizedChatMessages::to_model_input_values()`
2. `chat::prepare_messages_for_template()`
3. minijinja `chat` template rendering
4. tokenizer encode

`prepare_messages_for_template()` applies Qwen/sglang-specific template
compatibility:

- text content parts are flattened into a string because most chat templates
  expect plain string content.
- function tool call `arguments` strings are parsed into JSON objects when
  possible, because Hugging Face chat templates expect objects there.
- Qwen3 empty thinking tool-call content is normalized for template parity.

Tools have the same split. Raw serialized tools are used for conversation
identity. `tools_for_template()` and `normalize_tools_for_template()` produce the
sglang-compatible tool JSON used only when rendering.

## Conversation Matching

`chat::prepare_stateful_input()` asks
`ConversationStore::find_longest_prefix()` for the longest stored normalized
message prefix with the same group id, model, raw tools, `ModelChatFormat`, and
`ResponseParser`.
`NormalizedChatMessages::starts_with()` applies replay-prefix semantics. Most
messages must match exactly. Assistant messages with non-empty generated content
match on role, name, refusal, and content; echoed structured `tool_calls` do not
block replay when the generated content is identical. This handles clients that
send both raw generated `<tool_call>` text in `content` and structured
`tool_calls` for the same assistant output.

The matched prefix is replayed only when the unmatched suffix is compatible with
the incremental renderer:

- empty suffix: replay the matched prefix tokens.
- user/tool suffix: render with the `qwen_suffix` template and append those
  tokens.
- user/tool suffix that cannot be incrementally rendered: return `BadRequest`.
- suffix beginning with a non-replayable role, such as assistant: the candidate
  is not treated as a replayable match; if no replayable match exists, start a
  new conversation with a full render.

The old fixture-only token-prefix matching is gone. Fixtures now use the same
`ConversationStore` and normalized-message prefix logic as production.

## Parser Path

Generated output is not parsed back into OpenAI request messages. The response
path is:

1. sglang returns `output_ids`.
2. Turnstile decodes them with the tokenizer.
3. `parse_tool_calls()` produces `ParsedOutput`.
4. `ParsedOutput.messages` is a normalized assistant message created by
   `NormalizedChatMessages::from_assistant_output()`.
5. `record_conversation_turn()` stores those normalized output messages in the
   conversation tree.
6. response formatting projects the single assistant message through
   `assistant_content()` and `assistant_tool_calls()`.

The parser edge is best-effort. `parse_qwen_tool_calls()` scans decoded text for
Qwen tool-call tags. If a tagged body parses as JSON, the function name is read
from `name` and the function argument string is produced from the `arguments`
field. If the body is malformed, the parser emits a `parse_failure` function
tool call with the raw body as the argument string.

Because parser output and request normalization share the same Rust type,
callers must still keep provenance in mind. Request-side `NormalizedChatMessages`
comes from structured OpenAI input and is used for identity. Parser-side
`NormalizedChatMessages` is recovered from flat generated text and is only as
precise as the parser.

## Training Data

`ConversationSegment::Input` and `ConversationSegment::Output` both store
`NormalizedChatMessages` plus token data. `training::sequences_for_group()`
flattens conversation paths into `TrainingSequence` token lists, segment info,
logprobs, routed experts, and weight versions.

Fixture training JSON is generated through `fixture_support::training_json()`,
which now mirrors production:

- normalize fixture request messages with `normalize_request_for_matching()`.
- parse decoded fixture output into `ParsedOutput.messages`.
- use `ConversationStore::find_longest_prefix()` for normalized-message matching.
- append replayable suffixes or start a new conversation for non-replayable
  suffixes.
