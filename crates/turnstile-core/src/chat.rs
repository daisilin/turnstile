use async_openai::types::chat::{
    ChatChoice, ChatCompletionResponseMessage, CompletionUsage, CreateChatCompletionRequest,
    CreateChatCompletionResponse, FinishReason, Role, StopConfiguration,
};
use axum::{Extension, Json, extract::State};
use tracing::Instrument;

use crate::error::AppError;
use crate::sglang::{GenerateRequest, GenerateResponse, SamplingParams};
use crate::{AppState, GroupId, RequestRecord, backend_url};

// HF chat templates expect tool_call arguments as a JSON object, not the string that OpenAI uses.
pub(crate) fn prepare_messages_for_template(messages: &mut serde_json::Value) {
    let Some(msgs) = messages.as_array_mut() else {
        return;
    };
    for msg in msgs {
        let Some(tool_calls) = msg.get_mut("tool_calls") else {
            continue;
        };
        let Some(tool_calls) = tool_calls.as_array_mut() else {
            continue;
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

// async-openai response structs include fields OpenAI has deprecated (function_call,
// system_fingerprint). They don't impl Default, so we must set them explicitly.
#[allow(deprecated)]
pub async fn chat_completions(
    State(state): State<AppState>,
    Extension(group_id): Extension<GroupId>,
    Json(req): Json<CreateChatCompletionRequest>,
) -> Result<Json<CreateChatCompletionResponse>, AppError> {
    let span = tracing::info_span!(
        "chat_completions",
        model = %req.model,
        input_tokens = tracing::field::Empty,
        output_tokens = tracing::field::Empty,
        backend_latency_ms = tracing::field::Empty,
    );

    async {
        let mut messages_json = serde_json::to_value(&req.messages)
            .map_err(|e| AppError::BadRequest(format!("message serialization error: {e}")))?;
        prepare_messages_for_template(&mut messages_json);

        let tools_json = req
            .tools
            .as_ref()
            .map(serde_json::to_value)
            .transpose()
            .map_err(|e| AppError::BadRequest(format!("tools serialization error: {e}")))?;

        let tmpl = state
            .chat_template
            .get_template("chat")
            .map_err(|e| AppError::Internal(format!("template error: {e}")))?;
        let prompt = tmpl
            .render(minijinja::context! {
                messages => messages_json,
                tools => tools_json,
                add_generation_prompt => true,
            })
            .map_err(|e| AppError::BadRequest(format!("template render error: {e}")))?;

        let encoding = state
            .tokenizer
            .encode(prompt.as_str(), false)
            .map_err(|e| AppError::Internal(format!("tokenize error: {e}")))?;
        let input_ids = encoding.get_ids().to_vec();
        let input_len = input_ids.len();
        tracing::Span::current().record("input_tokens", input_len);

        let max_new_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(32);

        let stop = req.stop.map(|s| match s {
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

        let client = reqwest::Client::new();
        let backend = backend_url();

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
            .map_err(|e| {
                AppError::BackendUnavailable(format!("backend response parse error: {e}"))
            })?;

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

        let text = state
            .tokenizer
            .decode(&output_ids, true)
            .map_err(|e| AppError::Internal(format!("decode error: {e}")))?;

        let prompt_tokens = input_len as u32;
        let completion_tokens = output_ids.len() as u32;
        tracing::Span::current().record("output_tokens", completion_tokens);

        tracing::debug!(prompt_tokens, completion_tokens, "chat completion finished");

        let response = CreateChatCompletionResponse {
            id: format!("turnstile-{}", uuid::Uuid::new_v4()),
            object: "chat.completion".to_string(),
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs() as u32,
            model: req.model.clone(),
            choices: vec![ChatChoice {
                index: 0,
                message: ChatCompletionResponseMessage {
                    role: Role::Assistant,
                    content: Some(text),
                    refusal: None,
                    tool_calls: None,
                    annotations: None,
                    function_call: None,
                    audio: None,
                },
                finish_reason: Some(FinishReason::Stop),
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
        };

        state
            .request_log
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(RequestRecord {
                group_id: group_id.0,
                model: req.model.clone(),
                input_tokens: input_ids,
                output_tokens: output_ids,
                logprobs,
                timestamp: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
            });

        Ok(Json(response))
    }
    .instrument(span)
    .await
}
