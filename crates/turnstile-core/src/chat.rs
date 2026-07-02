use async_openai::types::chat::{
    ChatChoice, ChatChoiceStream, ChatCompletionMessageToolCall,
    ChatCompletionMessageToolCallChunk, ChatCompletionMessageToolCalls,
    ChatCompletionRequestMessage, ChatCompletionRequestUserMessage,
    ChatCompletionRequestUserMessageContent, ChatCompletionResponseMessage,
    ChatCompletionStreamResponseDelta, ChatCompletionToolChoiceOption, ChatCompletionTools,
    CompletionUsage, CreateChatCompletionRequest, CreateChatCompletionResponse,
    CreateChatCompletionStreamResponse, FinishReason, FunctionCall, FunctionCallStream,
    FunctionType, Role, StopConfiguration, ToolChoiceOptions,
};
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use serde::Serialize;
use std::sync::Arc;
use tokio_stream::StreamExt;
use tracing::Instrument;

use crate::conversation::{
    CompletedConversationTurn, ConversationMatch, ConversationMetadata, ConversationTarget,
    PendingConversationTurn,
};
use crate::error::AppError;
use crate::normalized::{NormalizedChatMessages, NormalizedRole};
use crate::output::{ModelChatFormat, ResponseParseContext, parse_tool_calls};
use crate::processor::ProcessedMultimodalData;
use crate::routed_experts::RoutedExperts;
use crate::sglang::{GenerateRequest, SamplingParams, SglangFinishReason};
use crate::tool_calls::ParsedOutput;
use crate::{AppState, GroupId, ResponseParser, routed_experts};

#[derive(Serialize)]
struct RequestLogEntry {
    timestamp: u64,
    group_id: String,
    model: String,
    messages: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<serde_json::Value>,
    rendered_prompt: String,
    output: String,
    input_tokens: usize,
    output_tokens: usize,
}

async fn write_request_log(path: &std::path::Path, entry: &RequestLogEntry) {
    use tokio::io::AsyncWriteExt;

    let Ok(mut line) = serde_json::to_string(entry) else {
        tracing::warn!("failed to serialize request log entry");
        return;
    };
    line.push('\n');

    let file = tokio::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .await;
    match file {
        Ok(mut f) => {
            let _ = f.write_all(line.as_bytes()).await;
            let _ = f.flush().await;
        }
        Err(e) => tracing::warn!(error = %e, "failed to open request log file"),
    }
}

// HF chat templates expect tool_call arguments as a JSON object, not the string that OpenAI uses.
pub(crate) fn prepare_messages_for_template(
    messages: &mut [serde_json::Value],
    model_chat_format: ModelChatFormat,
) {
    for msg in messages {
        flatten_content_parts(msg);

        normalize_empty_thinking_tool_call(msg, model_chat_format);

        let tool_calls = match msg.get_mut("tool_calls").and_then(|v| v.as_array_mut()) {
            Some(arr) if !arr.is_empty() => arr,
            _ => continue,
        };
        for tc in tool_calls {
            let Some(func) = tc.get_mut("function") else {
                continue;
            };
            let Some(args_str) = func.get("arguments").and_then(|a| a.as_str()) else {
                continue;
            };
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(args_str) {
                func["arguments"] = parsed;
            }
        }
    }
}

fn normalize_empty_thinking_tool_call(
    msg: &mut serde_json::Value,
    model_chat_format: ModelChatFormat,
) {
    if model_chat_format != ModelChatFormat::Qwen3 {
        return;
    }
    if msg.get("role").and_then(|v| v.as_str()) != Some("assistant") {
        return;
    }
    let has_tool_calls = msg
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| !arr.is_empty());
    if !has_tool_calls {
        return;
    }
    let Some(content) = msg.get("content").and_then(|v| v.as_str()) else {
        return;
    };
    if content.trim() != "<think>\n</think>" {
        return;
    }

    msg["content"] = serde_json::Value::String("<think>\n</think>\n".to_string());
    msg["reasoning_content"] = serde_json::Value::String(String::new());
}

/// When `content` is an array of content parts, concatenate all text parts into
/// a single string. Most chat templates expect `content` to be a plain string.
/// See vLLM's _parse_chat_message_content_parts: https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/chat_utils.py
fn flatten_content_parts(msg: &mut serde_json::Value) {
    let Some(content) = msg.get("content") else {
        return;
    };
    let Some(parts) = content.as_array() else {
        return;
    };
    if parts
        .iter()
        .any(|part| part.get("type").and_then(|t| t.as_str()) == Some("image"))
    {
        return;
    }
    let mut text = String::new();
    for part in parts {
        if part.get("type").and_then(|t| t.as_str()) == Some("text")
            && let Some(t) = part.get("text").and_then(|t| t.as_str())
        {
            text.push_str(t);
        }
    }
    msg["content"] = serde_json::Value::String(text);
}

// sglang runs pydantic model_dump() on tool definitions before passing them to the
// chat template, which adds "strict": false and reorders function keys to
// (description, name, parameters, strict). We replicate that here so our rendered
// prompt matches sglang's token-for-token.
pub(crate) fn normalize_tools_for_template(tools: &mut serde_json::Value) {
    let Some(tools) = tools.as_array_mut() else {
        return;
    };
    for tool in tools {
        let Some(func) = tool.get("function") else {
            continue;
        };
        let description = func
            .get("description")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let name = func.get("name").cloned().unwrap_or(serde_json::Value::Null);
        let parameters = func
            .get("parameters")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let strict = func
            .get("strict")
            .cloned()
            .unwrap_or(serde_json::Value::Bool(false));

        let mut ordered = serde_json::Map::new();
        ordered.insert("description".to_string(), description);
        ordered.insert("name".to_string(), name);
        ordered.insert("parameters".to_string(), parameters);
        ordered.insert("strict".to_string(), strict);
        tool["function"] = serde_json::Value::Object(ordered);
    }
}

struct BackendResult {
    input_ids: Vec<u32>,
    output_ids: Vec<u32>,
    logprobs: Vec<f64>,
    routed_experts: Option<RoutedExperts>,
    weight_version: Option<String>,
    finish_reason_override: Option<FinishReason>,
    matched_stop: Option<serde_json::Value>,
    output_resumable: bool,
    output_needs_assistant_close: bool,
    rendered_prompt: String,
    pending_turn: PendingConversationTurn,
}

pub(crate) fn sglang_finish_reason_override(reason: &SglangFinishReason) -> Option<FinishReason> {
    if reason.is_length() {
        Some(FinishReason::Length)
    } else {
        None
    }
}

pub(crate) fn sglang_matched_stop(reason: &SglangFinishReason) -> Option<serde_json::Value> {
    if reason.kind == "stop" {
        reason.matched.clone()
    } else {
        None
    }
}

struct BackendAbortOnDrop {
    backend: Arc<dyn crate::backend::Backend>,
    rid: Option<String>,
}

impl BackendAbortOnDrop {
    fn new(backend: Arc<dyn crate::backend::Backend>, rid: String) -> Self {
        Self {
            backend,
            rid: Some(rid),
        }
    }

    fn disarm(&mut self) {
        self.rid = None;
    }
}

impl Drop for BackendAbortOnDrop {
    fn drop(&mut self) {
        let Some(rid) = self.rid.take() else {
            return;
        };
        let backend = Arc::clone(&self.backend);
        tokio::spawn(async move {
            backend.abort_request(&rid).await;
        });
    }
}

fn messages_for_template(
    messages: &NormalizedChatMessages,
    model_chat_format: ModelChatFormat,
) -> Result<Vec<serde_json::Value>, AppError> {
    let mut values = messages.to_model_input_values();
    prepare_messages_for_template(&mut values, model_chat_format);
    Ok(values)
}

pub(crate) fn normalize_request_for_matching(
    state: &AppState,
    group_id: &GroupId,
    req: &CreateChatCompletionRequest,
) -> Result<(NormalizedChatMessages, Option<serde_json::Value>), AppError> {
    let messages = NormalizedChatMessages::from_oai_for_group(
        req.messages.clone(),
        &state.image_store,
        &group_id.0,
    )
    .map_err(|e| AppError::BadRequest(format!("message normalization error: {e}")))?;
    let tools = req
        .tools
        .as_ref()
        .map(serde_json::to_value)
        .transpose()
        .map_err(|e| AppError::BadRequest(format!("tools serialization error: {e}")))?;
    Ok((messages, tools))
}

fn tools_for_template(
    req: &CreateChatCompletionRequest,
) -> Result<Option<serde_json::Value>, AppError> {
    if matches!(
        req.tool_choice,
        Some(ChatCompletionToolChoiceOption::Mode(
            ToolChoiceOptions::None
        ))
    ) {
        return Ok(None);
    }
    let mut tools = req
        .tools
        .as_ref()
        .map(serde_json::to_value)
        .transpose()
        .map_err(|e| AppError::BadRequest(format!("tools serialization error: {e}")))?;
    if let Some(t) = tools.as_mut() {
        normalize_tools_for_template(t);
    }
    Ok(tools)
}

// Fixture/rendering helper: normalized messages plus sglang-compatible tools.
// Matching uses normalize_request_for_matching(), which returns normalized
// messages plus the raw tool JSON used for conversation identity.
pub(crate) fn serialize_request_for_template(
    state: &AppState,
    group_id: &GroupId,
    req: &CreateChatCompletionRequest,
) -> Result<(NormalizedChatMessages, Option<serde_json::Value>), AppError> {
    let messages = NormalizedChatMessages::from_oai_for_group(
        req.messages.clone(),
        &state.image_store,
        &group_id.0,
    )
    .map_err(|e| AppError::BadRequest(format!("message normalization error: {e}")))?;
    Ok((messages, tools_for_template(req)?))
}

fn render_chat_template(
    state: &AppState,
    messages: &NormalizedChatMessages,
    tools: Option<&serde_json::Value>,
    add_generation_prompt: bool,
) -> Result<String, AppError> {
    let messages = messages_for_template(messages, state.model_chat_format)?;
    let tmpl = state
        .chat_template
        .get_template("chat")
        .map_err(|e| AppError::Internal(format!("template error: {e}")))?;
    tmpl.render(minijinja::context! {
        messages => messages,
        tools => tools,
        add_generation_prompt => add_generation_prompt,
    })
    .map_err(|e| AppError::BadRequest(format!("template render error: {e}")))
}

fn tokenize_text(state: &AppState, text: &str, error_context: &str) -> Result<Vec<u32>, AppError> {
    let encoding = state
        .tokenizer
        .encode(text, false)
        .map_err(|e| AppError::Internal(format!("{error_context}: {e}")))?;
    Ok(encoding.get_ids().to_vec())
}

fn expand_qwen_vl_image_placeholders(
    prompt: &str,
    image_token_counts: &[usize],
) -> Result<String, AppError> {
    const IMAGE_TOKEN: &str = "<|image_pad|>";

    let mut expanded = String::with_capacity(prompt.len());
    let mut remaining = prompt;
    for (index, count) in image_token_counts.iter().copied().enumerate() {
        if count == 0 {
            return Err(AppError::Internal(format!(
                "image placeholder {index} has zero image tokens"
            )));
        }
        let Some(pos) = remaining.find(IMAGE_TOKEN) else {
            return Err(AppError::Internal(format!(
                "rendered multimodal prompt has fewer image placeholders than processed images: missing placeholder {index}"
            )));
        };
        expanded.push_str(&remaining[..pos]);
        for _ in 0..count {
            expanded.push_str(IMAGE_TOKEN);
        }
        remaining = &remaining[pos + IMAGE_TOKEN.len()..];
    }

    if remaining.contains(IMAGE_TOKEN) {
        return Err(AppError::Internal(
            "rendered multimodal prompt has more image placeholders than processed images"
                .to_string(),
        ));
    }

    expanded.push_str(remaining);
    Ok(expanded)
}

fn tokenize_multimodal_prompt(
    state: &AppState,
    prompt: &str,
    image_token_counts: &[usize],
) -> Result<(String, Vec<u32>), AppError> {
    let expanded_prompt = expand_qwen_vl_image_placeholders(prompt, image_token_counts)?;
    let input_ids = tokenize_text(state, &expanded_prompt, "tokenize multimodal prompt error")?;
    Ok((expanded_prompt, input_ids))
}

fn build_image_data_for_backend(
    state: &AppState,
    messages: &NormalizedChatMessages,
) -> Result<Vec<String>, AppError> {
    use base64::Engine;

    let refs = messages.image_refs();
    let mut out = Vec::with_capacity(refs.len());
    for image_ref in &refs {
        let bytes = state.image_store.get(image_ref).ok_or_else(|| {
            AppError::Internal(format!(
                "image_store missing bytes for ref {}",
                image_ref.to_hex()
            ))
        })?;
        let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
        out.push(format!("data:image/png;base64,{encoded}"));
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct QwenVlPromptTokenIds {
    vision_start: u32,
    image_pad: u32,
    vision_end: u32,
}

fn qwen_vl_prompt_token_ids(state: &AppState) -> Result<QwenVlPromptTokenIds, AppError> {
    let vision_start = state
        .tokenizer
        .token_to_id("<|vision_start|>")
        .ok_or_else(|| {
            AppError::Internal(
                "tokenizer is missing Qwen-VL <|vision_start|> token for multimodal backend request"
                    .to_string(),
            )
        })?;
    let image_pad = state
        .tokenizer
        .token_to_id("<|image_pad|>")
        .ok_or_else(|| {
            AppError::Internal(
                "tokenizer is missing Qwen-VL <|image_pad|> token for multimodal backend request"
                    .to_string(),
            )
        })?;
    let vision_end = state
        .tokenizer
        .token_to_id("<|vision_end|>")
        .ok_or_else(|| {
            AppError::Internal(
                "tokenizer is missing Qwen-VL <|vision_end|> token for multimodal backend request"
                    .to_string(),
            )
        })?;

    Ok(QwenVlPromptTokenIds {
        vision_start,
        image_pad,
        vision_end,
    })
}

fn collapse_qwen_vl_image_pad_spans(input_ids: &[u32], tokens: QwenVlPromptTokenIds) -> Vec<u32> {
    let mut out = Vec::with_capacity(input_ids.len());
    let mut i = 0;
    while i < input_ids.len() {
        if input_ids[i] == tokens.vision_start {
            let mut j = i + 1;
            let mut image_pad_count = 0;
            while j < input_ids.len() && input_ids[j] == tokens.image_pad {
                image_pad_count += 1;
                j += 1;
            }
            if image_pad_count > 0 && j < input_ids.len() && input_ids[j] == tokens.vision_end {
                out.push(tokens.vision_start);
                out.push(tokens.image_pad);
                out.push(tokens.vision_end);
                i = j + 1;
                continue;
            }
        }

        out.push(input_ids[i]);
        i += 1;
    }
    out
}

pub(crate) fn input_ids_for_backend(
    state: &AppState,
    input_ids: &[u32],
    has_images: bool,
) -> Result<Vec<u32>, AppError> {
    if !has_images {
        return Ok(input_ids.to_vec());
    }

    // Released SGLang raw-image `/generate` paths detokenize `input_ids` before
    // calling the HF multimodal processor. If we send the expanded training
    // sequence here, that detokenized text contains one `<|image_pad|>` per
    // visual patch and Qwen-VL processors interpret those as many image
    // placeholders. Collapse each image span to the template-level placeholder
    // for the backend request only; Turnstile still stores expanded ids for
    // local prefix accounting.
    let tokens = qwen_vl_prompt_token_ids(state)?;
    Ok(collapse_qwen_vl_image_pad_spans(input_ids, tokens))
}

const SUFFIX_ANCHOR_TEXT: &str = "turnstile suffix anchor 78b2b58c3b5940d7a41ef9d8b7f37b2c";

fn fake_suffix_anchor_messages() -> Result<NormalizedChatMessages, AppError> {
    NormalizedChatMessages::from_oai(vec![ChatCompletionRequestMessage::User(
        ChatCompletionRequestUserMessage {
            content: ChatCompletionRequestUserMessageContent::Text(SUFFIX_ANCHOR_TEXT.to_string()),
            name: None,
        },
    )])
    .map_err(|e| AppError::Internal(format!("fake suffix anchor normalization error: {e}")))
}

fn suffix_starts_with_assistant(suffix_messages: &NormalizedChatMessages) -> bool {
    suffix_messages
        .as_slice()
        .first()
        .is_some_and(|message| message.role == NormalizedRole::Assistant)
}

fn find_suffix_anchor_end(prompt: &str) -> Result<usize, AppError> {
    let Some(anchor_start) = prompt.find(SUFFIX_ANCHOR_TEXT) else {
        return Err(AppError::Internal(
            "expected assistant suffix render did not contain fake suffix anchor text".into(),
        ));
    };
    let anchor_end = anchor_start + SUFFIX_ANCHOR_TEXT.len();
    if prompt[anchor_end..].contains(SUFFIX_ANCHOR_TEXT) {
        return Err(AppError::Internal(
            "expected assistant suffix render contained fake suffix anchor text more than once"
                .into(),
        ));
    }
    Ok(anchor_end)
}

fn longest_suffix_prefix_overlap(prefix: &str, suffix: &str, max_len: usize) -> usize {
    let limit = prefix.len().min(suffix.len()).min(max_len);
    (0..=limit)
        .rev()
        .find(|&len| {
            prefix.is_char_boundary(prefix.len() - len)
                && suffix.is_char_boundary(len)
                && prefix.ends_with(&suffix[..len])
        })
        .unwrap_or(0)
}

// String-only core of the suffix renderer. Given a prefix already rendered as
// text, return the delta string that `suffix_messages` contribute when rendered
// as a continuation of that prefix. The fake anchor stands in for "whatever came
// before"; rendering [anchor, ...suffix] and subtracting the anchor's own
// rendered envelope yields the suffix's contribution in mid-conversation
// position. No tokenization or image handling happens here so the same logic can
// be looped one message at a time (see `render_incrementally_and_tokenize`).
//
// `is_last` controls whether the trailing generation prompt
// (`<|im_start|>assistant\n`) is emitted: the matched-suffix caller always wants
// it; the incremental loop only wants it after the final message.
fn render_suffix_prompt(
    state: &AppState,
    prefix_prompt: &str,
    prefix_needs_assistant_close: bool,
    suffix_messages: &NormalizedChatMessages,
    tools: Option<&serde_json::Value>,
    is_last: bool,
) -> Result<String, AppError> {
    let base_messages = fake_suffix_anchor_messages()?;
    let mut extended_messages = base_messages.as_slice().to_vec();
    extended_messages.extend_from_slice(suffix_messages.as_slice());
    let extended_messages = NormalizedChatMessages(extended_messages);

    let base_prompt = render_chat_template(state, &base_messages, tools, false)?;
    let anchor_tail = &base_prompt[find_suffix_anchor_end(&base_prompt)?..];
    let extended_prompt = render_chat_template(state, &extended_messages, tools, is_last)?;
    let candidate_suffix = &extended_prompt[find_suffix_anchor_end(&extended_prompt)?..];
    if !candidate_suffix.starts_with(anchor_tail) {
        return Err(AppError::Internal(
            "expected assistant suffix render did not preserve fake anchor tail".into(),
        ));
    }

    let overlap_len =
        longest_suffix_prefix_overlap(prefix_prompt, candidate_suffix, anchor_tail.len());
    let suffix_prompt = if overlap_len > 0 {
        candidate_suffix[overlap_len..].to_string()
    } else if !suffix_starts_with_assistant(suffix_messages) {
        // Non-length tool-call stops can already end at their rendered
        // terminator; length stops are the case that must synthesize a close.
        if prefix_needs_assistant_close {
            candidate_suffix.to_string()
        } else {
            candidate_suffix[anchor_tail.trim_end().len()..].to_string()
        }
    } else {
        let after_anchor_tail = &candidate_suffix[anchor_tail.len()..];
        let base_with_generation_prompt = render_chat_template(state, &base_messages, tools, true)?;
        let generation_candidate =
            &base_with_generation_prompt[find_suffix_anchor_end(&base_with_generation_prompt)?..];
        if !generation_candidate.starts_with(anchor_tail) {
            return Err(AppError::Internal(
                "expected assistant suffix render did not preserve fake generation anchor tail"
                    .into(),
            ));
        }
        let assistant_prompt = &generation_candidate[anchor_tail.len()..];
        if !after_anchor_tail.starts_with(assistant_prompt) {
            return Err(AppError::Internal(
                "expected assistant suffix render did not preserve assistant generation prompt"
                    .into(),
            ));
        }
        let assistant_overlap_len =
            longest_suffix_prefix_overlap(prefix_prompt, after_anchor_tail, assistant_prompt.len());
        if assistant_overlap_len == 0 {
            return Err(AppError::Internal(
                "expected assistant suffix render did not overlap matched prefix".into(),
            ));
        }
        after_anchor_tail[assistant_overlap_len..].to_string()
    };
    Ok(suffix_prompt)
}

// Tokenize an already-rendered suffix prompt, processing any images it contains.
// Shared by the matched-suffix path and the incremental from-scratch renderer.
fn tokenize_suffix_prompt(
    state: &AppState,
    suffix_prompt: &str,
    suffix_messages: &NormalizedChatMessages,
) -> Result<(String, Vec<u32>, Vec<ProcessedMultimodalData>), AppError> {
    let image_refs = suffix_messages.image_refs();
    if !image_refs.is_empty() {
        let Some(processor) = state.processor.as_ref() else {
            return Err(AppError::BadRequest(
                "request contains images but no multimodal processor is loaded for this model"
                    .to_string(),
            ));
        };
        let output = processor.process_images(&image_refs, &state.image_store)?;
        let (suffix_prompt, suffix_tokens) =
            tokenize_multimodal_prompt(state, suffix_prompt, &output.image_token_counts)?;
        return Ok((
            suffix_prompt,
            suffix_tokens,
            output.processed_multimodal_data,
        ));
    }

    let suffix_tokens = tokenize_text(state, suffix_prompt, "tokenize suffix error")?;
    Ok((suffix_prompt.to_string(), suffix_tokens, Vec::new()))
}

// Assemble the rendered prompt for `messages_to_append` ONE MESSAGE AT A TIME on
// top of an already-rendered `base_prefix_prompt`, then tokenize the appended
// text once. Each message is rendered as a continuation (via the anchor trick),
// so every assistant message lands in trailing position where chat templates that
// strip historical reasoning (e.g. Qwen3 thinking) leave its `<think>` intact.
// This keeps from-scratch renders consistent with the stateful append path
// instead of stripping CoT in a single wholesale template pass.
//
// `base_prefix_prompt` is "" for a pure from-scratch render and the decoded
// matched-prefix text when appending onto an existing conversation. Only the
// appended portion (`prompt_so_far[base_prefix_prompt.len()..]`) is tokenized, so
// the caller can prepend verbatim stored prefix tokens without re-tokenizing them.
pub(crate) fn render_incrementally_and_tokenize(
    state: &AppState,
    base_prefix_prompt: &str,
    base_needs_assistant_close: bool,
    messages_to_append: &NormalizedChatMessages,
    tools: Option<&serde_json::Value>,
) -> Result<(String, Vec<u32>, Vec<ProcessedMultimodalData>), AppError> {
    let messages = messages_to_append.as_slice();
    let mut prompt_so_far = base_prefix_prompt.to_string();

    for (index, message) in messages.iter().enumerate() {
        let is_last = index + 1 == messages.len();
        let one_message = NormalizedChatMessages(vec![message.clone()]);

        let delta = if prompt_so_far.is_empty() {
            // Genuine first message of a from-scratch render: render in true
            // leading position so the template injects its default system block /
            // tools preamble. The anchor path would discard that envelope.
            render_chat_template(state, &one_message, tools, is_last)?
        } else {
            // A continuation: append via the anchor trick. needs_assistant_close
            // only applies at the true seam against stored tokens (the first
            // appended message), never at synthetic interior seams.
            let needs_close = index == 0 && base_needs_assistant_close;
            render_suffix_prompt(
                state,
                &prompt_so_far,
                needs_close,
                &one_message,
                tools,
                is_last,
            )?
        };
        prompt_so_far.push_str(&delta);
    }

    let appended_prompt = prompt_so_far[base_prefix_prompt.len()..].to_string();
    tokenize_suffix_prompt(state, &appended_prompt, messages_to_append)
}

/// The result of stateful prompt assembly: the full prompt tokens/string to send
/// to the backend, plus the bookkeeping a caller needs to record the turn. This
/// is the shared output of [`stateful_input_from_match`], consumed both by the
/// server (which wraps it in a `PendingConversationTurn`) and by the fixture
/// regeneration tool (which only needs `prompt` + `input_ids`).
pub(crate) struct StatefulInput {
    /// Full input token ids: matched prefix tokens ++ freshly rendered suffix.
    pub(crate) input_ids: Vec<u32>,
    /// The prompt string the tokens decode to (best-effort decode of `input_ids`).
    pub(crate) prompt: String,
    /// Whether this extends an existing conversation, and which node.
    pub(crate) target: ConversationTarget,
    /// The messages contributed by this turn: the suffix when appending, or all
    /// messages on a from-scratch render.
    pub(crate) input_messages: NormalizedChatMessages,
    /// Tokens contributed by this turn (empty when the request is a verbatim
    /// prefix of a stored conversation, the suffix tokens when appending, or the
    /// full tokens on a from-scratch render).
    pub(crate) input_tokens: Vec<u32>,
    /// Multimodal payloads contributed by this turn (parallels `input_tokens`).
    pub(crate) input_processed_multimodal_data: Vec<ProcessedMultimodalData>,
    /// Multimodal payloads for the entire `input_ids` (matched prefix ++ suffix).
    pub(crate) full_input_processed_multimodal_data: Vec<ProcessedMultimodalData>,
}

/// Stateful prompt assembly, shared by the production server path
/// ([`prepare_stateful_input`]) and the fixture regeneration tool
/// (`fixture_support::render_prompt_and_tokens_for_regeneration`). Given the
/// longest-prefix match already resolved by the caller (the server holds a live
/// `Mutex<ConversationStore>` and releases it before rendering; the fixture tool
/// builds its store from recorded fixtures), produce the tokens/prompt to send.
///
/// Three cases:
/// - matched, request is a verbatim prefix of the stored conversation: replay the
///   stored tokens unchanged (no new render);
/// - matched with a remaining suffix: render only the suffix as a continuation of
///   the matched prefix and stitch `prefix_tokens ++ suffix_tokens`;
/// - no match: render the whole thing from scratch.
///
/// Centralizing this guarantees fixtures are generated by the same code that
/// serves them, so they cannot silently drift.
pub(crate) fn stateful_input_from_match(
    state: &AppState,
    matched: Option<ConversationMatch>,
    messages: &NormalizedChatMessages,
    template_tools: Option<&serde_json::Value>,
) -> Result<StatefulInput, AppError> {
    if let Some(matched) = matched {
        let suffix_messages = messages.suffix_from(matched.prefix_len);
        if suffix_messages.is_empty() {
            let input_ids = matched.tokens;
            let prompt = state
                .tokenizer
                .decode(&input_ids, false)
                .unwrap_or_else(|_| String::new());
            return Ok(StatefulInput {
                input_ids,
                prompt,
                target: ConversationTarget::Append(matched.id),
                input_messages: suffix_messages,
                input_tokens: Vec::new(),
                input_processed_multimodal_data: Vec::new(),
                full_input_processed_multimodal_data: matched.processed_multimodal_data,
            });
        }

        let matched_prefix_prompt = state
            .tokenizer
            .decode(&matched.tokens, false)
            .map_err(|e| AppError::Internal(format!("decode matched prefix error: {e}")))?;
        let (suffix_prompt, suffix_tokens, suffix_processed_multimodal_data) =
            render_incrementally_and_tokenize(
                state,
                &matched_prefix_prompt,
                matched.needs_assistant_close,
                &suffix_messages,
                template_tools,
            )?;
        let mut input_ids = matched.tokens;
        input_ids.extend_from_slice(&suffix_tokens);
        let mut full_processed_multimodal_data = matched.processed_multimodal_data;
        full_processed_multimodal_data.extend_from_slice(&suffix_processed_multimodal_data);
        let prompt = state
            .tokenizer
            .decode(&input_ids, false)
            .unwrap_or(suffix_prompt);
        return Ok(StatefulInput {
            input_ids,
            prompt,
            target: ConversationTarget::Append(matched.id),
            input_messages: suffix_messages,
            input_tokens: suffix_tokens,
            input_processed_multimodal_data: suffix_processed_multimodal_data,
            full_input_processed_multimodal_data: full_processed_multimodal_data,
        });
    }

    let (prompt, input_ids, processed_multimodal_data) =
        render_incrementally_and_tokenize(state, "", false, messages, template_tools)?;
    // From-scratch render: the whole turn is "new", so the per-turn tokens are the
    // full tokens (no stored prefix to subtract). The server records this turn with
    // `input_tokens`/`input_processed_multimodal_data`, hence they mirror the full
    // values rather than being empty.
    Ok(StatefulInput {
        input_ids: input_ids.clone(),
        prompt,
        target: ConversationTarget::New,
        input_messages: messages.clone(),
        input_tokens: input_ids,
        input_processed_multimodal_data: processed_multimodal_data.clone(),
        full_input_processed_multimodal_data: processed_multimodal_data,
    })
}

fn prepare_stateful_input(
    state: &AppState,
    group_id: &GroupId,
    req: &CreateChatCompletionRequest,
    messages: &NormalizedChatMessages,
    match_tools: Option<&serde_json::Value>,
    template_tools: Option<&serde_json::Value>,
) -> Result<(Vec<u32>, String, PendingConversationTurn), AppError> {
    let all_input_messages = messages.clone();
    let matched = {
        let conversations = state
            .conversations
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        conversations.find_longest_prefix(
            &group_id.0,
            &req.model,
            match_tools,
            state.model_chat_format,
            state.response_parser,
            &all_input_messages,
        )
    };

    let StatefulInput {
        input_ids,
        prompt,
        target,
        input_messages,
        input_tokens,
        input_processed_multimodal_data,
        full_input_processed_multimodal_data,
    } = stateful_input_from_match(state, matched, &all_input_messages, template_tools)?;

    let pending_turn = PendingConversationTurn {
        target,
        group_id: group_id.0.clone(),
        model: req.model.clone(),
        tools: match_tools.cloned(),
        model_chat_format: state.model_chat_format,
        response_parser: state.response_parser,
        all_input_messages,
        input_messages,
        input_tokens,
        input_processed_multimodal_data,
        full_input_tokens: input_ids.clone(),
        full_input_processed_multimodal_data,
    };

    Ok((input_ids, prompt, pending_turn))
}

fn max_new_tokens_for_group(
    state: &AppState,
    group_id: &GroupId,
    input_token_count: usize,
    requested_max_tokens: u32,
) -> Result<u32, AppError> {
    let metadata = state
        .groups
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&group_id.0)
        .ok_or_else(|| AppError::NotFound(format!("unknown group id: {}", group_id.0)))?;

    let Some(max_trajectory_tokens) = metadata.max_trajectory_tokens else {
        return Ok(requested_max_tokens);
    };
    let max_trajectory_tokens = max_trajectory_tokens as usize;
    if input_token_count >= max_trajectory_tokens {
        return Err(AppError::BadRequest(format!(
            "The input ({input_token_count} tokens) is longer than the model's context length ({max_trajectory_tokens} tokens)."
        )));
    }

    let remaining = (max_trajectory_tokens - input_token_count) as u32;
    Ok(requested_max_tokens.min(remaining))
}

#[allow(deprecated)]
async fn call_backend(
    state: &AppState,
    group_id: &GroupId,
    req: &CreateChatCompletionRequest,
) -> Result<BackendResult, AppError> {
    let (messages, match_tools) = normalize_request_for_matching(state, group_id, req)?;
    let template_tools = tools_for_template(req)?;
    let (input_ids, prompt, pending_turn) = prepare_stateful_input(
        state,
        group_id,
        req,
        &messages,
        match_tools.as_ref(),
        template_tools.as_ref(),
    )?;
    tracing::Span::current().record("input_tokens", input_ids.len());

    let requested_max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(state.default_max_tokens);
    let max_new_tokens =
        max_new_tokens_for_group(state, group_id, input_ids.len(), requested_max_tokens)?;

    let stop = req.stop.clone().map(|s| match s {
        StopConfiguration::String(s) => vec![s],
        StopConfiguration::StringArray(v) => v,
    });

    let image_data = build_image_data_for_backend(state, &messages)?;
    let backend_input_ids = input_ids_for_backend(state, &input_ids, !image_data.is_empty())?;

    let backend_rid = format!("turnstile-{}", uuid::Uuid::new_v4());
    let gen_req = GenerateRequest {
        input_ids: backend_input_ids,
        sampling_params: SamplingParams {
            max_new_tokens,
            temperature: req.temperature.map(|v| v as f64),
            top_p: req.top_p.map(|v| v as f64),
            stop,
            frequency_penalty: req.frequency_penalty.map(|v| v as f64),
            presence_penalty: req.presence_penalty.map(|v| v as f64),
        },
        return_logprob: true,
        return_routed_experts: state.return_routed_experts,
        image_data,
    };

    let backend_start = std::time::Instant::now();

    let mut abort_on_drop =
        BackendAbortOnDrop::new(Arc::clone(&state.backend), backend_rid.clone());
    let gen_result = crate::backend::with_request_rid(
        backend_rid,
        state.backend.generate(&gen_req, &group_id.0),
    )
    .await;
    abort_on_drop.disarm();
    let gen_data = gen_result?;

    let backend_latency_ms = backend_start.elapsed().as_millis() as u64;
    tracing::Span::current().record("backend_latency_ms", backend_latency_ms);

    let finish_reason_override = gen_data
        .meta_info
        .finish_reason
        .as_ref()
        .and_then(sglang_finish_reason_override);
    let matched_stop = if matches!(
        state.response_parser,
        ResponseParser::QwenSglang | ResponseParser::Glm45Sglang
    ) {
        gen_data
            .meta_info
            .finish_reason
            .as_ref()
            .and_then(sglang_matched_stop)
    } else {
        None
    };
    let output_resumable = true;
    let output_needs_assistant_close =
        matches!(finish_reason_override.as_ref(), Some(FinishReason::Length));
    let weight_version = gen_data.meta_info.weight_version.clone();
    let output_ids = gen_data.output_ids;
    let routed_experts = gen_data
        .meta_info
        .routed_experts
        .as_deref()
        .map(routed_experts::decode)
        .transpose()?;
    let logprobs: Vec<f64> = gen_data
        .meta_info
        .output_token_logprobs
        .iter()
        .map(|(lp, _, _)| *lp)
        .collect();
    assert_eq!(
        logprobs.len(),
        output_ids.len(),
        "sglang returned {} logprobs but {} output tokens",
        logprobs.len(),
        output_ids.len(),
    );

    tracing::Span::current().record("output_tokens", output_ids.len());
    tracing::debug!(
        prompt_tokens = input_ids.len(),
        completion_tokens = output_ids.len(),
        "chat completion finished"
    );

    let rendered_prompt = prompt;

    Ok(BackendResult {
        input_ids,
        output_ids,
        logprobs,
        routed_experts,
        weight_version,
        finish_reason_override,
        matched_stop,
        output_resumable,
        output_needs_assistant_close,
        rendered_prompt,
        pending_turn,
    })
}

fn record_conversation_turn(
    state: &AppState,
    result: &BackendResult,
    output_messages: NormalizedChatMessages,
) {
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let mut conversations = state
        .conversations
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let pending = &result.pending_turn;

    let metadata = || ConversationMetadata {
        group_id: pending.group_id.clone(),
        model: pending.model.clone(),
        tools: pending.tools.clone(),
        model_chat_format: pending.model_chat_format,
        response_parser: pending.response_parser,
    };
    let turn = |input_messages: NormalizedChatMessages,
                input_tokens: Vec<u32>,
                input_processed_multimodal_data: Vec<ProcessedMultimodalData>| {
        CompletedConversationTurn {
            input_messages,
            input_tokens,
            input_processed_multimodal_data,
            output_messages: output_messages.clone(),
            output_tokens: result.output_ids.clone(),
            logprobs: result.logprobs.clone(),
            routed_experts: result.routed_experts.clone(),
            weight_version: result.weight_version.clone(),
            output_resumable: result.output_resumable,
            output_needs_assistant_close: result.output_needs_assistant_close,
            timestamp,
        }
    };

    match pending.target {
        ConversationTarget::New => {
            conversations.start_conversation(
                metadata(),
                turn(
                    pending.input_messages.clone(),
                    pending.input_tokens.clone(),
                    pending.input_processed_multimodal_data.clone(),
                ),
            );
        }
        ConversationTarget::Append(id) => {
            if !conversations.append_turn_with_routed_experts_mode(
                id,
                turn(
                    pending.input_messages.clone(),
                    pending.input_tokens.clone(),
                    pending.input_processed_multimodal_data.clone(),
                ),
                state.routed_experts_mode,
            ) {
                conversations.start_conversation(
                    metadata(),
                    turn(
                        pending.all_input_messages.clone(),
                        pending.full_input_tokens.clone(),
                        pending.full_input_processed_multimodal_data.clone(),
                    ),
                );
            }
        }
    }
}

// async-openai response structs include fields OpenAI has deprecated (function_call,
// system_fingerprint). They don't impl Default, so we must set them explicitly.
#[allow(deprecated)]
pub async fn chat_completions(
    State(state): State<AppState>,
    Extension(group_id): Extension<GroupId>,
    Json(req): Json<CreateChatCompletionRequest>,
) -> Result<Response, AppError> {
    let span = tracing::info_span!(
        "chat_completions",
        model = %req.model,
        stream = req.stream.unwrap_or(false),
        input_tokens = tracing::field::Empty,
        output_tokens = tracing::field::Empty,
        backend_latency_ms = tracing::field::Empty,
    );

    async {
        let stream = req.stream == Some(true);
        let cr = complete(&state, &group_id, &req).await?;
        if stream {
            Ok(format_stream(cr))
        } else {
            Ok(format_non_stream(cr))
        }
    }
    .instrument(span)
    .await
}

#[allow(deprecated)]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_response_at(
    id: String,
    model: &str,
    created: u32,
    text: &str,
    prompt_tokens: u32,
    completion_tokens: u32,
    response_parser: ResponseParser,
    tools: Option<&[ChatCompletionTools]>,
    tool_choice: Option<&ChatCompletionToolChoiceOption>,
    seeded: bool,
    finish_reason_override: Option<FinishReason>,
) -> CreateChatCompletionResponse {
    let mut parsed = parse_tool_calls(
        text,
        ResponseParseContext {
            response_parser,
            tools,
            tool_choice,
            history_tool_calls_count: 0,
            seeded,
        },
    );
    let force_empty_tool_calls = parsed.force_empty_tool_calls;
    if let Some(finish_reason) = finish_reason_override {
        parsed.finish_reason = finish_reason;
    }
    let chunks = build_stream_chunks_from_parsed(&id, model, created, &parsed);
    accumulate_chunks(
        &id,
        model,
        created,
        prompt_tokens,
        completion_tokens,
        &chunks,
        force_empty_tool_calls,
    )
}

struct CompletionResult {
    id: String,
    model: String,
    created: u32,
    prompt_tokens: u32,
    completion_tokens: u32,
    parsed_output: ParsedOutput,
    matched_stop: Option<serde_json::Value>,
    tools: Option<Vec<ChatCompletionTools>>,
}

#[allow(deprecated)]
async fn complete(
    state: &AppState,
    group_id: &GroupId,
    req: &CreateChatCompletionRequest,
) -> Result<CompletionResult, AppError> {
    let result = call_backend(state, group_id, req).await?;
    let metadata = state.response_metadata.as_ref().map(|queue| {
        queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
            .expect("fixture response metadata queue exhausted")
    });
    let id = metadata
        .as_ref()
        .map(|m| m.id.clone())
        .unwrap_or_else(|| format!("turnstile-{}", uuid::Uuid::new_v4()));
    let created = metadata.as_ref().map(|m| m.created).unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as u32
    });
    let seeded = metadata.is_some();

    let prompt_tokens = result.input_ids.len() as u32;
    let output_token_count = result.output_ids.len();
    let output_text = state
        .tokenizer
        .decode(&result.output_ids, true)
        .map_err(|e| AppError::Internal(format!("decode error: {e}")))?;
    let mut parsed_output = parse_tool_calls(
        &output_text,
        ResponseParseContext {
            response_parser: state.response_parser,
            tools: req.tools.as_deref(),
            tool_choice: req.tool_choice.as_ref(),
            history_tool_calls_count: 0,
            seeded,
        },
    );
    if let Some(finish_reason) = result.finish_reason_override {
        parsed_output.finish_reason = finish_reason;
    }

    record_conversation_turn(state, &result, parsed_output.messages.clone());

    if let Some(ref log_path) = state.request_log_path {
        let messages_json = serde_json::to_value(&req.messages).unwrap_or_default();
        let tools_json = req
            .tools
            .as_ref()
            .and_then(|t| serde_json::to_value(t).ok());
        let entry = RequestLogEntry {
            timestamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            group_id: group_id.0.clone(),
            model: req.model.clone(),
            messages: messages_json,
            tools: tools_json,
            rendered_prompt: result.rendered_prompt,
            output: output_text,
            input_tokens: prompt_tokens as usize,
            output_tokens: output_token_count,
        };
        let path = log_path.clone();
        tokio::spawn(async move {
            write_request_log(&path, &entry).await;
        });
    }

    Ok(CompletionResult {
        id,
        model: req.model.clone(),
        created,
        prompt_tokens,
        completion_tokens: output_token_count as u32,
        parsed_output,
        matched_stop: result.matched_stop,
        tools: req.tools.clone(),
    })
}

fn format_non_stream(cr: CompletionResult) -> Response {
    let chunks = build_stream_chunks_from_parsed(&cr.id, &cr.model, cr.created, &cr.parsed_output);
    let response = accumulate_chunks(
        &cr.id,
        &cr.model,
        cr.created,
        cr.prompt_tokens,
        cr.completion_tokens,
        &chunks,
        cr.parsed_output.force_empty_tool_calls,
    );
    let response_value =
        non_stream_response_value(response, cr.matched_stop.as_ref(), cr.tools.as_deref())
            .expect("chat completion response should serialize");
    Json(response_value).into_response()
}

fn format_stream(cr: CompletionResult) -> Response {
    let chunks = build_stream_chunks_from_parsed(&cr.id, &cr.model, cr.created, &cr.parsed_output);

    let stream = tokio_stream::iter(chunks)
        .map(|chunk| {
            let data = serde_json::to_string(&chunk).unwrap();
            Event::default().data(data)
        })
        .chain(tokio_stream::once(Event::default().data("[DONE]")))
        .map(Ok::<_, std::convert::Infallible>);

    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[allow(deprecated)]
fn build_stream_chunks_from_parsed(
    id: &str,
    model: &str,
    created: u32,
    parsed: &ParsedOutput,
) -> Vec<CreateChatCompletionStreamResponse> {
    let mut chunks: Vec<CreateChatCompletionStreamResponse> = Vec::new();

    chunks.push(CreateChatCompletionStreamResponse {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices: vec![ChatChoiceStream {
            index: 0,
            delta: ChatCompletionStreamResponseDelta {
                role: Some(Role::Assistant),
                content: None,
                tool_calls: None,
                refusal: None,
                function_call: None,
            },
            finish_reason: None,
            logprobs: None,
        }],
        usage: None,
        service_tier: None,
        system_fingerprint: None,
    });

    if let Some(content) = parsed.assistant_content() {
        chunks.push(CreateChatCompletionStreamResponse {
            id: id.to_string(),
            object: "chat.completion.chunk".to_string(),
            created,
            model: model.to_string(),
            choices: vec![ChatChoiceStream {
                index: 0,
                delta: ChatCompletionStreamResponseDelta {
                    role: None,
                    content: Some(content),
                    tool_calls: None,
                    refusal: None,
                    function_call: None,
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: None,
            service_tier: None,
            system_fingerprint: None,
        });
    }

    if let Some(tool_calls) = parsed.assistant_tool_calls() {
        for (i, tc) in tool_calls.iter().enumerate() {
            let (tc_id, name, arguments) = match tc {
                async_openai::types::chat::ChatCompletionMessageToolCalls::Function(f) => (
                    f.id.clone(),
                    f.function.name.clone(),
                    f.function.arguments.clone(),
                ),
                _ => continue,
            };
            chunks.push(CreateChatCompletionStreamResponse {
                id: id.to_string(),
                object: "chat.completion.chunk".to_string(),
                created,
                model: model.to_string(),
                choices: vec![ChatChoiceStream {
                    index: 0,
                    delta: ChatCompletionStreamResponseDelta {
                        role: None,
                        content: None,
                        tool_calls: Some(vec![ChatCompletionMessageToolCallChunk {
                            index: i as u32,
                            id: Some(tc_id),
                            r#type: Some(FunctionType::Function),
                            function: Some(FunctionCallStream {
                                name: Some(name),
                                arguments: Some(arguments),
                            }),
                        }]),
                        refusal: None,
                        function_call: None,
                    },
                    finish_reason: None,
                    logprobs: None,
                }],
                usage: None,
                service_tier: None,
                system_fingerprint: None,
            });
        }
    }

    chunks.push(CreateChatCompletionStreamResponse {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        choices: vec![ChatChoiceStream {
            index: 0,
            delta: ChatCompletionStreamResponseDelta {
                role: None,
                content: None,
                tool_calls: None,
                refusal: None,
                function_call: None,
            },
            finish_reason: Some(parsed.finish_reason),
            logprobs: None,
        }],
        usage: None,
        service_tier: None,
        system_fingerprint: None,
    });

    chunks
}

#[allow(deprecated)]
fn accumulate_chunks(
    id: &str,
    model: &str,
    created: u32,
    prompt_tokens: u32,
    completion_tokens: u32,
    chunks: &[CreateChatCompletionStreamResponse],
    force_empty_tool_calls: bool,
) -> CreateChatCompletionResponse {
    let mut content: Option<String> = None;
    let mut tool_calls: Vec<ChatCompletionMessageToolCalls> = Vec::new();
    let mut finish_reason = FinishReason::Stop;

    for chunk in chunks {
        for choice in &chunk.choices {
            if let Some(ref c) = choice.delta.content {
                content.get_or_insert_with(String::new).push_str(c);
            }
            if let Some(ref tcs) = choice.delta.tool_calls {
                for tc in tcs {
                    let name = tc
                        .function
                        .as_ref()
                        .and_then(|f| f.name.clone())
                        .unwrap_or_default();
                    let arguments = tc
                        .function
                        .as_ref()
                        .and_then(|f| f.arguments.clone())
                        .unwrap_or_default();
                    let tc_id = tc.id.clone().unwrap_or_default();
                    tool_calls.push(ChatCompletionMessageToolCalls::Function(
                        ChatCompletionMessageToolCall {
                            id: tc_id,
                            function: FunctionCall { name, arguments },
                        },
                    ));
                }
            }
            if let Some(fr) = choice.finish_reason {
                finish_reason = fr;
            }
        }
    }

    let message_tool_calls = if tool_calls.is_empty()
        && (finish_reason == FinishReason::ToolCalls || force_empty_tool_calls)
    {
        // Match SGLang's non-streaming response shape for malformed tool-call
        // blocks: the empty list records that tool-call syntax was detected but
        // no valid calls were parsed. Keep it even when a length stop overrides
        // the parser's tool-call finish reason.
        Some(Vec::new())
    } else if tool_calls.is_empty() {
        None
    } else {
        Some(tool_calls)
    };

    CreateChatCompletionResponse {
        id: id.to_string(),
        object: "chat.completion".to_string(),
        created,
        model: model.to_string(),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatCompletionResponseMessage {
                role: Role::Assistant,
                content,
                refusal: None,
                tool_calls: message_tool_calls,
                annotations: None,
                function_call: None,
                audio: None,
            },
            finish_reason: Some(finish_reason),
            logprobs: None,
        }],
        usage: Some(CompletionUsage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            ..Default::default()
        }),
        service_tier: None,
        system_fingerprint: None,
    }
}

pub(crate) fn non_stream_response_value(
    response: CreateChatCompletionResponse,
    matched_stop: Option<&serde_json::Value>,
    tools: Option<&[ChatCompletionTools]>,
) -> Result<serde_json::Value, serde_json::Error> {
    let mut value = serde_json::to_value(response)?;
    add_sglang_non_stream_tool_call_indices(&mut value, tools);
    add_sglang_matched_stop(&mut value, matched_stop);
    Ok(value)
}

fn add_sglang_matched_stop(
    response: &mut serde_json::Value,
    matched_stop: Option<&serde_json::Value>,
) {
    let Some(matched_stop) = matched_stop else {
        return;
    };
    let Some(choices) = response
        .get_mut("choices")
        .and_then(serde_json::Value::as_array_mut)
    else {
        return;
    };

    for choice in choices {
        if choice
            .get("finish_reason")
            .and_then(serde_json::Value::as_str)
            != Some("stop")
        {
            continue;
        }
        let Some(choice) = choice.as_object_mut() else {
            continue;
        };
        choice.insert("matched_stop".to_string(), matched_stop.clone());
    }
}

fn tool_name_indices(
    tools: Option<&[ChatCompletionTools]>,
) -> std::collections::HashMap<String, u32> {
    let mut indices = std::collections::HashMap::new();
    if let Some(tools) = tools {
        for (i, tool) in tools.iter().enumerate() {
            let name = match tool {
                ChatCompletionTools::Function(function) => &function.function.name,
                ChatCompletionTools::Custom(custom) => &custom.custom.name,
            };
            indices.entry(name.clone()).or_insert(i as u32);
        }
    }
    indices
}

fn add_sglang_non_stream_tool_call_indices(
    response: &mut serde_json::Value,
    tools: Option<&[ChatCompletionTools]>,
) {
    let tool_indices = tool_name_indices(tools);
    let Some(choices) = response
        .get_mut("choices")
        .and_then(serde_json::Value::as_array_mut)
    else {
        return;
    };

    for choice in choices {
        let Some(tool_calls) = choice
            .get_mut("message")
            .and_then(|message| message.get_mut("tool_calls"))
            .and_then(serde_json::Value::as_array_mut)
        else {
            continue;
        };

        for tool_call in tool_calls {
            let Some(tool_call) = tool_call.as_object_mut() else {
                continue;
            };
            // SGLang includes an index field on non-streaming tool calls even
            // though the OpenAI Rust response type only models it on streamed
            // tool-call chunks. SGLang sets it to the called function's position
            // in the request's tools list (`_get_tool_indices`); names not found
            // in the tools (e.g. the permissive parser's "parse_failure") fall
            // back to 0. Add it at the JSON boundary to keep fixture parity
            // without replacing the upstream request/response structs.
            let index = tool_call
                .get("function")
                .and_then(|function| function.get("name"))
                .and_then(serde_json::Value::as_str)
                .and_then(|name| tool_indices.get(name).copied())
                .unwrap_or(0);
            tool_call.insert("index".to_string(), serde_json::json!(index));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_qwen_vl_image_placeholders_repeats_each_placeholder_count() {
        let prompt = "a<|image_pad|>b<|image_pad|>c";
        assert_eq!(
            expand_qwen_vl_image_placeholders(prompt, &[2, 3]).unwrap(),
            "a<|image_pad|><|image_pad|>b<|image_pad|><|image_pad|><|image_pad|>c"
        );
    }

    #[test]
    fn expand_qwen_vl_image_placeholders_rejects_count_mismatches() {
        assert!(matches!(
            expand_qwen_vl_image_placeholders("a<|image_pad|>", &[1, 1]),
            Err(AppError::Internal(_))
        ));
        assert!(matches!(
            expand_qwen_vl_image_placeholders("a<|image_pad|><|image_pad|>", &[1]),
            Err(AppError::Internal(_))
        ));
    }

    #[test]
    fn collapse_qwen_vl_image_pad_spans_collapses_each_expanded_image_span() {
        let tokens = QwenVlPromptTokenIds {
            vision_start: 10,
            image_pad: 11,
            vision_end: 12,
        };
        let input = vec![1, 10, 11, 11, 11, 12, 2, 10, 11, 11, 12, 3, 10, 12, 4];

        assert_eq!(
            collapse_qwen_vl_image_pad_spans(&input, tokens),
            vec![1, 10, 11, 12, 2, 10, 11, 12, 3, 10, 12, 4]
        );
    }

    #[test]
    fn collapse_qwen_vl_image_pad_spans_leaves_non_image_pad_tokens_unchanged() {
        let tokens = QwenVlPromptTokenIds {
            vision_start: 10,
            image_pad: 11,
            vision_end: 12,
        };
        let input = vec![1, 11, 11, 2, 10, 13, 11, 12, 3];

        assert_eq!(collapse_qwen_vl_image_pad_spans(&input, tokens), input);
    }

    #[test]
    fn prepare_messages_flattens_text_only_content_arrays() {
        let mut messages = vec![serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "hello "},
                {"type": "text", "text": "world"}
            ]
        })];

        prepare_messages_for_template(&mut messages, ModelChatFormat::Qwen);

        assert_eq!(messages[0]["content"], "hello world");
    }

    #[test]
    fn prepare_messages_preserves_multimodal_content_arrays() {
        let mut messages = vec![serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "look "},
                {"type": "image", "image": "<turnstile-image>"},
                {"type": "text", "text": "here"}
            ]
        })];

        prepare_messages_for_template(&mut messages, ModelChatFormat::Qwen);

        assert_eq!(
            messages[0]["content"],
            serde_json::json!([
                {"type": "text", "text": "look "},
                {"type": "image", "image": "<turnstile-image>"},
                {"type": "text", "text": "here"}
            ])
        );
    }
}
