use async_openai::types::chat::{
    ChatChoice, ChatChoiceStream, ChatCompletionMessageToolCall,
    ChatCompletionMessageToolCallChunk, ChatCompletionMessageToolCalls,
    ChatCompletionResponseMessage, ChatCompletionStreamResponseDelta, CompletionUsage,
    CreateChatCompletionRequest, CreateChatCompletionResponse, CreateChatCompletionStreamResponse,
    FinishReason, FunctionCall, FunctionCallStream, FunctionType, Role, StopConfiguration,
};
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use serde::Serialize;
use tokio_stream::StreamExt;
use tracing::Instrument;

use crate::audit;
use crate::error::AppError;
use crate::output::{ToolCallFormat, parse_tool_calls};
use crate::sglang::{GenerateRequest, GenerateResponse, SamplingParams};
use crate::{AppState, GroupId, RequestRecord};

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
    messages: &mut serde_json::Value,
    tool_call_format: ToolCallFormat,
) {
    let Some(msgs) = messages.as_array_mut() else {
        return;
    };
    for msg in msgs {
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
    rendered_prompt: String,
}

// Copies req.messages and req.tools into owned JSON values and applies the
// sglang-compatible transforms (parse tool_call arguments, reorder tool keys).
// The original req is not mutated — only the local copies.
pub(crate) fn serialize_request_for_template(
    req: &CreateChatCompletionRequest,
    tool_call_format: ToolCallFormat,
) -> Result<(serde_json::Value, Option<serde_json::Value>), AppError> {
    let mut messages = serde_json::to_value(&req.messages)
        .map_err(|e| AppError::BadRequest(format!("message serialization error: {e}")))?;
    prepare_messages_for_template(&mut messages, tool_call_format);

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
    messages: &serde_json::Value,
    tools: Option<&serde_json::Value>,
) -> Result<(String, Vec<u32>), AppError> {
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

#[allow(deprecated)]
async fn call_backend(
    state: &AppState,
    req: &CreateChatCompletionRequest,
    group_id: &str,
    response_id: &str,
) -> Result<BackendResult, AppError> {
    let (messages_json, tools_json) = serialize_request_for_template(req, state.tool_call_format)?;
    let (prompt, input_ids) = render_and_tokenize(state, &messages_json, tools_json.as_ref())?;
    tracing::Span::current().record("input_tokens", input_ids.len());

    let max_new_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(32);

    let stop = req.stop.clone().map(|s| match s {
        StopConfiguration::String(s) => vec![s],
        StopConfiguration::StringArray(v) => v,
    });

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
    };

    let client = &state.http_client;
    let backend = &state.backend_url;

    let backend_start = std::time::Instant::now();

    let gen_resp = client
        .post(format!("{backend}/generate"))
        .json(&gen_req)
        .send()
        .await
        .map_err(|e| AppError::BackendUnavailable(format!("backend request failed: {e}")))?;

    let gen_data: GenerateResponse = gen_resp
        .json()
        .await
        .map_err(|e| AppError::BackendUnavailable(format!("backend response parse error: {e}")))?;

    let backend_latency_ms = backend_start.elapsed().as_millis() as u64;
    tracing::Span::current().record("backend_latency_ms", backend_latency_ms);

    let output_ids = gen_data.output_ids;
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

    let rendered_prompt = prompt.clone();

    if let Some(cfg) = &state.audit_config {
        let audit_input = audit::AuditInput {
            config: std::sync::Arc::clone(cfg),
            client: state.http_client.clone(),
            backend_url: state.backend_url.clone(),
            model: req.model.clone(),
            group_id: group_id.to_string(),
            request_id: response_id.to_string(),
            rendered_prompt: prompt,
            turnstile_input_ids: input_ids.clone(),
            original_messages: messages_json,
            original_tools: tools_json,
        };
        tokio::spawn(audit::run_audit(audit_input));
    }

    Ok(BackendResult {
        input_ids,
        output_ids,
        logprobs,
        rendered_prompt,
    })
}

fn record_request(state: &AppState, group_id: &GroupId, model: &str, result: &BackendResult) {
    state
        .request_log
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(RequestRecord {
            group_id: group_id.0.clone(),
            model: model.to_string(),
            input_tokens: result.input_ids.clone(),
            output_tokens: result.output_ids.clone(),
            logprobs: result.logprobs.clone(),
            timestamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        });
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
pub(crate) fn build_response(
    id: String,
    model: &str,
    text: &str,
    prompt_tokens: u32,
    completion_tokens: u32,
    tool_call_format: ToolCallFormat,
    seeded: bool,
) -> CreateChatCompletionResponse {
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as u32;
    let chunks = build_stream_chunks(&id, model, created, text, tool_call_format, seeded);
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
    token_texts: Vec<String>,
    tool_call_format: ToolCallFormat,
}

#[allow(deprecated)]
async fn complete(
    state: &AppState,
    group_id: &GroupId,
    req: &CreateChatCompletionRequest,
) -> Result<CompletionResult, AppError> {
    let id = format!("turnstile-{}", uuid::Uuid::new_v4());
    let result = call_backend(state, req, &group_id.0, &id).await?;
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as u32;

    let mut token_texts: Vec<String> = Vec::with_capacity(result.output_ids.len());
    for (i, _) in result.output_ids.iter().enumerate() {
        let prefix = state
            .tokenizer
            .decode(&result.output_ids[..i], true)
            .map_err(|e| AppError::Internal(format!("decode error: {e}")))?;
        let with_token = state
            .tokenizer
            .decode(&result.output_ids[..=i], true)
            .map_err(|e| AppError::Internal(format!("decode error: {e}")))?;
        token_texts.push(with_token[prefix.len()..].to_string());
    }

    let prompt_tokens = result.input_ids.len() as u32;
    let output_token_count = result.output_ids.len();

    record_request(state, group_id, &req.model, &result);

    if let Some(ref log_path) = state.request_log_path {
        let messages_json = serde_json::to_value(&req.messages).unwrap_or_default();
        let tools_json = req
            .tools
            .as_ref()
            .and_then(|t| serde_json::to_value(t).ok());
        let output_text: String = token_texts.concat();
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
        token_texts,
        tool_call_format: state.tool_call_format,
    })
}

fn format_non_stream(cr: CompletionResult) -> Response {
    let text: String = cr.token_texts.concat();
    let completion_tokens = cr.token_texts.len() as u32;
    let response = build_response(
        cr.id,
        &cr.model,
        &text,
        cr.prompt_tokens,
        completion_tokens,
        cr.tool_call_format,
        false,
    );
    Json(response).into_response()
}

fn format_stream(cr: CompletionResult) -> Response {
    let text: String = cr.token_texts.concat();
    let chunks = build_stream_chunks(
        &cr.id,
        &cr.model,
        cr.created,
        &text,
        cr.tool_call_format,
        false,
    );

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
fn build_stream_chunks(
    id: &str,
    model: &str,
    created: u32,
    text: &str,
    tool_call_format: ToolCallFormat,
    seeded: bool,
) -> Vec<CreateChatCompletionStreamResponse> {
    let parsed = parse_tool_calls(text, tool_call_format, seeded);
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
