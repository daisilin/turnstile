use async_openai::types::chat::{
    ChatChoice, ChatChoiceStream, ChatCompletionMessageToolCall,
    ChatCompletionMessageToolCallChunk, ChatCompletionMessageToolCalls,
    ChatCompletionRequestAssistantMessage, ChatCompletionRequestAssistantMessageContent,
    ChatCompletionRequestMessage, ChatCompletionRequestToolMessageContent,
    ChatCompletionRequestUserMessageContent, ChatCompletionResponseMessage,
    ChatCompletionStreamResponseDelta, CompletionUsage, CreateChatCompletionRequest,
    CreateChatCompletionResponse, CreateChatCompletionStreamResponse, FinishReason, FunctionCall,
    FunctionCallStream, FunctionType, Role, StopConfiguration,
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
    CanonicalChatMessages, CompletedConversationTurn, ConversationMetadata, ConversationTarget,
    PendingConversationTurn,
};
use crate::error::AppError;
use crate::output::{ToolCallFormat, parse_tool_calls};
use crate::routed_experts::RoutedExperts;
use crate::sglang::{GenerateRequest, SamplingParams, SglangFinishReason};
use crate::tool_calls::ParsedOutput;
use crate::{AppState, GroupId, routed_experts};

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
    tool_call_format: ToolCallFormat,
) {
    for msg in messages {
        flatten_content_parts(msg);

        normalize_empty_thinking_tool_call(msg, tool_call_format);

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
    tool_call_format: ToolCallFormat,
) {
    if tool_call_format != ToolCallFormat::Qwen3ToolCall {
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
    output_resumable: bool,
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

fn openai_messages_to_values(
    messages: &[ChatCompletionRequestMessage],
) -> Result<Vec<serde_json::Value>, AppError> {
    let value = serde_json::to_value(messages)
        .map_err(|e| AppError::BadRequest(format!("message serialization error: {e}")))?;
    serde_json::from_value(value)
        .map_err(|e| AppError::BadRequest(format!("message canonicalization error: {e}")))
}

fn restore_openai_message_values(messages: &mut [serde_json::Value]) {
    for message in messages {
        if let Some(object) = message.as_object_mut() {
            object.remove("reasoning_content");
        }

        let Some(tool_calls) = message.get_mut("tool_calls").and_then(|v| v.as_array_mut()) else {
            continue;
        };
        for tool_call in tool_calls {
            let Some(arguments) = tool_call.pointer_mut("/function/arguments") else {
                continue;
            };
            if !arguments.is_string() {
                *arguments = serde_json::Value::String(arguments.to_string());
            }
        }
    }
}

fn canonicalize_openai_messages(
    messages: Vec<ChatCompletionRequestMessage>,
    tool_call_format: ToolCallFormat,
) -> Result<CanonicalChatMessages, AppError> {
    let mut values = openai_messages_to_values(&messages)?;
    prepare_messages_for_template(&mut values, tool_call_format);
    restore_openai_message_values(&mut values);
    let messages = serde_json::from_value::<Vec<ChatCompletionRequestMessage>>(
        serde_json::Value::Array(values),
    )
    .map_err(|e| AppError::BadRequest(format!("message canonicalization error: {e}")))?;
    Ok(messages.into())
}

fn messages_for_template(
    messages: &CanonicalChatMessages,
    tool_call_format: ToolCallFormat,
) -> Result<Vec<serde_json::Value>, AppError> {
    let mut values = openai_messages_to_values(messages.as_slice())?;
    prepare_messages_for_template(&mut values, tool_call_format);
    Ok(values)
}

// Copies req.messages and req.tools into owned values and applies the
// sglang-compatible transforms. Messages are stored as canonical OpenAI chat
// messages; template-only JSON tweaks are applied again at render time.
pub(crate) fn serialize_request_for_template(
    req: &CreateChatCompletionRequest,
    tool_call_format: ToolCallFormat,
) -> Result<(CanonicalChatMessages, Option<serde_json::Value>), AppError> {
    let messages = canonicalize_openai_messages(req.messages.clone(), tool_call_format)?;

    let mut tools = req
        .tools
        .as_ref()
        .map(serde_json::to_value)
        .transpose()
        .map_err(|e| AppError::BadRequest(format!("tools serialization error: {e}")))?;
    if let Some(t) = tools.as_mut() {
        normalize_tools_for_template(t);
    }

    Ok((messages, tools))
}

// Renders the chat template with the given messages/tools and tokenizes the
// result. Shared by call_backend and the fixture-based tokenization tests so
// both exercise the same pipeline.
pub(crate) fn render_and_tokenize(
    state: &AppState,
    messages: &CanonicalChatMessages,
    tools: Option<&serde_json::Value>,
) -> Result<(String, Vec<u32>), AppError> {
    let messages = messages_for_template(messages, state.tool_call_format)?;
    let tmpl = state
        .chat_template
        .get_template("chat")
        .map_err(|e| AppError::Internal(format!("template error: {e}")))?;
    let prompt = tmpl
        .render(minijinja::context! {
            messages => messages,
            tools => tools,
            add_generation_prompt => true,
        })
        .map_err(|e| AppError::BadRequest(format!("template render error: {e}")))?;

    let encoding = state
        .tokenizer
        .encode(prompt.as_str(), false)
        .map_err(|e| AppError::Internal(format!("tokenize error: {e}")))?;
    let input_ids = encoding.get_ids().to_vec();

    Ok((prompt, input_ids))
}

enum QwenSuffixMessage {
    User { content: String },
    Tool { content: String },
}

impl QwenSuffixMessage {
    fn from_chat_message(message: &ChatCompletionRequestMessage) -> Option<Self> {
        match message {
            ChatCompletionRequestMessage::User(message) => match &message.content {
                ChatCompletionRequestUserMessageContent::Text(content) => Some(Self::User {
                    content: content.clone(),
                }),
                ChatCompletionRequestUserMessageContent::Array(_) => None,
            },
            ChatCompletionRequestMessage::Tool(message) => match &message.content {
                ChatCompletionRequestToolMessageContent::Text(content) => Some(Self::Tool {
                    content: content.clone(),
                }),
                ChatCompletionRequestToolMessageContent::Array(_) => None,
            },
            _ => None,
        }
    }
}

#[derive(Serialize)]
struct QwenSuffixTurn {
    role: &'static str,
    content: String,
    tool_responses: Vec<String>,
}

fn qwen_suffix_turns(messages: &CanonicalChatMessages) -> Option<Vec<QwenSuffixTurn>> {
    let mut turns: Vec<QwenSuffixTurn> = Vec::new();

    for message in messages.as_slice() {
        match QwenSuffixMessage::from_chat_message(message)? {
            QwenSuffixMessage::User { content } => turns.push(QwenSuffixTurn {
                role: "user",
                content,
                tool_responses: Vec::new(),
            }),
            QwenSuffixMessage::Tool { content } => {
                if let Some(turn) = turns.last_mut().filter(|turn| turn.role == "tool") {
                    turn.tool_responses.push(content);
                } else {
                    turns.push(QwenSuffixTurn {
                        role: "tool",
                        content: String::new(),
                        tool_responses: vec![content],
                    });
                }
            }
        }
    }

    Some(turns)
}

fn render_qwen_suffix_messages(
    state: &AppState,
    messages: &CanonicalChatMessages,
) -> Result<Option<String>, AppError> {
    let Some(turns) = qwen_suffix_turns(messages) else {
        return Ok(None);
    };
    let tmpl = state
        .chat_template
        .get_template("qwen_suffix")
        .map_err(|e| AppError::Internal(format!("template error: {e}")))?;
    let mut prompt = tmpl
        .render(minijinja::context! {
            turns => turns,
        })
        .map_err(|e| AppError::BadRequest(format!("template render error: {e}")))?;
    if !prompt.ends_with('\n') {
        prompt.push('\n');
    }
    Ok(Some(prompt))
}

fn tokenize_suffix(
    state: &AppState,
    suffix_messages: &CanonicalChatMessages,
) -> Result<Option<(String, Vec<u32>)>, AppError> {
    let Some(suffix_prompt) = render_qwen_suffix_messages(state, suffix_messages)? else {
        return Ok(None);
    };

    let encoding = state
        .tokenizer
        .encode(suffix_prompt.as_str(), false)
        .map_err(|e| AppError::Internal(format!("tokenize suffix error: {e}")))?;
    Ok(Some((suffix_prompt, encoding.get_ids().to_vec())))
}

fn prepare_stateful_input(
    state: &AppState,
    group_id: &GroupId,
    req: &CreateChatCompletionRequest,
    messages: &CanonicalChatMessages,
    tools_json: Option<&serde_json::Value>,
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
            tools_json,
            state.tool_call_format,
            &all_input_messages,
        )
    };

    if let Some(matched) = matched {
        let suffix_messages = all_input_messages.suffix_from(matched.prefix_len);
        if suffix_messages.is_empty() {
            let input_ids = matched.tokens;
            let rendered_prompt = state
                .tokenizer
                .decode(&input_ids, false)
                .unwrap_or_else(|_| String::new());
            let pending_turn = PendingConversationTurn {
                target: ConversationTarget::Append(matched.id),
                group_id: group_id.0.clone(),
                model: req.model.clone(),
                tools: tools_json.cloned(),
                tool_call_format: state.tool_call_format,
                all_input_messages,
                input_messages: suffix_messages,
                input_tokens: Vec::new(),
                full_input_tokens: input_ids.clone(),
            };
            return Ok((input_ids, rendered_prompt, pending_turn));
        }

        if let Some((suffix_prompt, suffix_tokens)) = tokenize_suffix(state, &suffix_messages)? {
            let mut input_ids = matched.tokens;
            input_ids.extend_from_slice(&suffix_tokens);
            let rendered_prompt = state
                .tokenizer
                .decode(&input_ids, false)
                .unwrap_or_else(|_| suffix_prompt.clone());
            let pending_turn = PendingConversationTurn {
                target: ConversationTarget::Append(matched.id),
                group_id: group_id.0.clone(),
                model: req.model.clone(),
                tools: tools_json.cloned(),
                tool_call_format: state.tool_call_format,
                all_input_messages,
                input_messages: suffix_messages,
                input_tokens: suffix_tokens,
                full_input_tokens: input_ids.clone(),
            };
            return Ok((input_ids, rendered_prompt, pending_turn));
        }

        let (rendered_prompt, input_ids) = render_and_tokenize(state, messages, tools_json)?;
        if input_ids.starts_with(&matched.tokens) {
            let suffix_tokens = input_ids[matched.tokens.len()..].to_vec();
            let pending_turn = PendingConversationTurn {
                target: ConversationTarget::Append(matched.id),
                group_id: group_id.0.clone(),
                model: req.model.clone(),
                tools: tools_json.cloned(),
                tool_call_format: state.tool_call_format,
                all_input_messages,
                input_messages: suffix_messages,
                input_tokens: suffix_tokens,
                full_input_tokens: input_ids.clone(),
            };
            return Ok((input_ids, rendered_prompt, pending_turn));
        }

        tracing::debug!(
            group_id = %group_id.0,
            model = %req.model,
            "conversation prefix matched but suffix shape is unsupported; starting a new conversation"
        );
        let pending_turn = PendingConversationTurn {
            target: ConversationTarget::New,
            group_id: group_id.0.clone(),
            model: req.model.clone(),
            tools: tools_json.cloned(),
            tool_call_format: state.tool_call_format,
            all_input_messages: all_input_messages.clone(),
            input_messages: all_input_messages,
            input_tokens: input_ids.clone(),
            full_input_tokens: input_ids.clone(),
        };
        return Ok((input_ids, rendered_prompt, pending_turn));
    }

    let (prompt, input_ids) = render_and_tokenize(state, messages, tools_json)?;
    let pending_turn = PendingConversationTurn {
        target: ConversationTarget::New,
        group_id: group_id.0.clone(),
        model: req.model.clone(),
        tools: tools_json.cloned(),
        tool_call_format: state.tool_call_format,
        all_input_messages: all_input_messages.clone(),
        input_messages: all_input_messages,
        input_tokens: input_ids.clone(),
        full_input_tokens: input_ids.clone(),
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
            "input token count {input_token_count} reaches max_trajectory_tokens {max_trajectory_tokens}"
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
    let (messages, tools_json) = serialize_request_for_template(req, state.tool_call_format)?;
    let (input_ids, prompt, pending_turn) =
        prepare_stateful_input(state, group_id, req, &messages, tools_json.as_ref())?;
    tracing::Span::current().record("input_tokens", input_ids.len());

    let requested_max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(32);
    let max_new_tokens =
        max_new_tokens_for_group(state, group_id, input_ids.len(), requested_max_tokens)?;

    let stop = req.stop.clone().map(|s| match s {
        StopConfiguration::String(s) => vec![s],
        StopConfiguration::StringArray(v) => v,
    });

    let backend_rid = format!("turnstile-{}", uuid::Uuid::new_v4());
    let gen_req = GenerateRequest {
        input_ids: input_ids.clone(),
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
    };

    let backend_start = std::time::Instant::now();

    let mut abort_on_drop =
        BackendAbortOnDrop::new(Arc::clone(&state.backend), backend_rid.clone());
    let gen_result =
        crate::backend::with_request_rid(backend_rid, state.backend.generate(&gen_req)).await;
    abort_on_drop.disarm();
    let gen_data = gen_result?;

    let backend_latency_ms = backend_start.elapsed().as_millis() as u64;
    tracing::Span::current().record("backend_latency_ms", backend_latency_ms);

    let finish_reason_override = gen_data
        .meta_info
        .finish_reason
        .as_ref()
        .and_then(sglang_finish_reason_override);
    let output_resumable = !matches!(finish_reason_override.as_ref(), Some(FinishReason::Length));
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
        output_resumable,
        rendered_prompt,
        pending_turn,
    })
}

#[allow(deprecated)]
fn canonical_assistant_messages(
    parsed: &ParsedOutput,
    tool_call_format: ToolCallFormat,
) -> Result<CanonicalChatMessages, AppError> {
    canonicalize_openai_messages(
        vec![ChatCompletionRequestMessage::Assistant(
            ChatCompletionRequestAssistantMessage {
                content: parsed
                    .content
                    .clone()
                    .map(ChatCompletionRequestAssistantMessageContent::Text),
                refusal: None,
                name: None,
                audio: None,
                tool_calls: parsed.tool_calls.clone(),
                function_call: None,
            },
        )],
        tool_call_format,
    )
}

fn record_conversation_turn(
    state: &AppState,
    result: &BackendResult,
    output_messages: CanonicalChatMessages,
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
        tool_call_format: pending.tool_call_format,
    };
    let turn =
        |input_messages: CanonicalChatMessages, input_tokens: Vec<u32>| CompletedConversationTurn {
            input_messages,
            input_tokens,
            output_messages: output_messages.clone(),
            output_tokens: result.output_ids.clone(),
            logprobs: result.logprobs.clone(),
            routed_experts: result.routed_experts.clone(),
            weight_version: result.weight_version.clone(),
            output_resumable: result.output_resumable,
            timestamp,
        };

    match pending.target {
        ConversationTarget::New => {
            conversations.start_conversation(
                metadata(),
                turn(pending.input_messages.clone(), pending.input_tokens.clone()),
            );
        }
        ConversationTarget::Append(id) => {
            if !conversations.append_turn(
                id,
                turn(pending.input_messages.clone(), pending.input_tokens.clone()),
            ) {
                conversations.start_conversation(
                    metadata(),
                    turn(
                        pending.all_input_messages.clone(),
                        pending.full_input_tokens.clone(),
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
    tool_call_format: ToolCallFormat,
    seeded: bool,
    finish_reason_override: Option<FinishReason>,
) -> CreateChatCompletionResponse {
    let mut parsed = parse_tool_calls(text, tool_call_format, seeded);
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
    )
}

struct CompletionResult {
    id: String,
    model: String,
    created: u32,
    prompt_tokens: u32,
    completion_tokens: u32,
    parsed_output: ParsedOutput,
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
    let mut parsed_output = parse_tool_calls(&output_text, state.tool_call_format, seeded);
    if let Some(finish_reason) = result.finish_reason_override {
        parsed_output.finish_reason = finish_reason;
    }
    let assistant_messages = canonical_assistant_messages(&parsed_output, state.tool_call_format)?;

    record_conversation_turn(state, &result, assistant_messages);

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
    );
    Json(response).into_response()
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

    if let Some(ref content) = parsed.content {
        chunks.push(CreateChatCompletionStreamResponse {
            id: id.to_string(),
            object: "chat.completion.chunk".to_string(),
            created,
            model: model.to_string(),
            choices: vec![ChatChoiceStream {
                index: 0,
                delta: ChatCompletionStreamResponseDelta {
                    role: None,
                    content: Some(content.clone()),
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

    if let Some(ref tool_calls) = parsed.tool_calls {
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
                tool_calls: if tool_calls.is_empty() {
                    None
                } else {
                    Some(tool_calls)
                },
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
