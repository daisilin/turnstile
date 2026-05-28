use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use async_openai::types::chat::{CreateChatCompletionRequest, StopConfiguration};
use serde::{Deserialize, Serialize};

use crate::backend::{self, Backend};
use crate::conversation::{CompletedConversationTurn, ConversationMetadata, ConversationStore};
use crate::error::AppError;
use crate::normalized::{NormalizedChatMessages, NormalizedRole};
use crate::output::parse_tool_calls;
use crate::routed_experts;
use crate::sglang::{GenerateRequest, GenerateResponse, SamplingParams};
use crate::{chat, load_model, training};

pub const FIXTURE_CREATED: u32 = 1_700_000_000;

#[derive(Clone, Copy)]
pub struct FixtureModelConfig {
    pub alias: &'static str,
    pub hf_id: &'static str,
}

pub const MODEL_CONFIGS: &[FixtureModelConfig] = &[
    FixtureModelConfig {
        alias: "qwen2_5_0_5b_instruct",
        hf_id: "Qwen/Qwen2.5-0.5B-Instruct",
    },
    FixtureModelConfig {
        alias: "qwen1_5_moe_a2_7b_chat",
        hf_id: "Qwen/Qwen1.5-MoE-A2.7B-Chat",
    },
    FixtureModelConfig {
        alias: "qwen3_0_6b",
        hf_id: "Qwen/Qwen3-0.6B",
    },
];

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct FixtureSettings {
    pub return_routed_experts: bool,
}

#[derive(Deserialize, Serialize)]
pub struct RequestFixture {
    pub request: serde_json::Value,
    pub response: serde_json::Value,
    pub input_tokens: Vec<u32>,
    pub sglang_response: serde_json::Value,
}

struct NoopBackend;

impl Backend for NoopBackend {
    fn generate<'a>(
        &'a self,
        _req: &'a GenerateRequest,
    ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse, AppError>> + Send + 'a>> {
        Box::pin(async {
            Err(AppError::Internal(
                "fixture support backend should not be called".into(),
            ))
        })
    }

    fn abort_request<'a>(&'a self, _rid: &'a str) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        Box::pin(async {})
    }
}

fn noop_backend() -> Arc<dyn backend::Backend> {
    Arc::new(NoopBackend)
}

pub fn fixtures_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tokenization")
}

pub fn load_fixture_settings(case_dir: &std::path::Path) -> FixtureSettings {
    let path = case_dir.join("settings.json");
    if !path.exists() {
        return FixtureSettings::default();
    }

    serde_json::from_str(
        &std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("reading fixture settings {}: {e}", path.display())),
    )
    .unwrap_or_else(|e| panic!("parsing fixture settings {}: {e}", path.display()))
}

pub fn response_id(case: &str, number: usize) -> String {
    format!("turnstile-fixture-{case}-{number}")
}

pub fn model_config_for_model(model: &str) -> Option<FixtureModelConfig> {
    MODEL_CONFIGS.iter().copied().find(|cfg| cfg.hf_id == model)
}

pub fn render_prompt_and_tokens(
    req: &CreateChatCompletionRequest,
) -> Result<(String, Vec<u32>), AppError> {
    let state = load_model(&req.model, noop_backend());
    let (messages, tools) = chat::serialize_request_for_template(req, state.tool_call_format)?;
    chat::render_and_tokenize(&state, &messages, tools.as_ref())
}

pub fn decode_tokens(
    model: &str,
    tokens: &[u32],
    skip_special_tokens: bool,
) -> Result<String, String> {
    let state = load_model(model, noop_backend());
    state
        .tokenizer
        .decode(tokens, skip_special_tokens)
        .map_err(|e| format!("decode error: {e}"))
}

#[allow(deprecated)]
pub fn generate_request_for_chat(
    req: &CreateChatCompletionRequest,
    input_tokens: Vec<u32>,
    settings: FixtureSettings,
) -> GenerateRequest {
    let max_new_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(32);
    let stop = req.stop.clone().map(|s| match s {
        StopConfiguration::String(s) => vec![s],
        StopConfiguration::StringArray(v) => v,
    });

    GenerateRequest {
        input_ids: input_tokens,
        sampling_params: SamplingParams {
            max_new_tokens,
            temperature: req.temperature.map(|v| v as f64),
            top_p: req.top_p.map(|v| v as f64),
            stop,
            frequency_penalty: req.frequency_penalty.map(|v| v as f64),
            presence_penalty: req.presence_penalty.map(|v| v as f64),
        },
        return_logprob: true,
        return_routed_experts: settings.return_routed_experts,
    }
}

pub fn expected_response(
    case: &str,
    number: usize,
    req: &CreateChatCompletionRequest,
    input_tokens: &[u32],
    sglang_response: &GenerateResponse,
) -> Result<serde_json::Value, String> {
    let state = load_model(&req.model, noop_backend());
    let output_tokens = &sglang_response.output_ids;
    let text = state
        .tokenizer
        .decode(output_tokens, true)
        .map_err(|e| format!("decode error: {e}"))?;
    let finish_reason_override = sglang_response
        .meta_info
        .finish_reason
        .as_ref()
        .and_then(chat::sglang_finish_reason_override);
    serde_json::to_value(chat::build_response_at(
        response_id(case, number),
        &req.model,
        FIXTURE_CREATED,
        &text,
        input_tokens.len() as u32,
        output_tokens.len() as u32,
        state.tool_call_format,
        true,
        finish_reason_override,
    ))
    .map_err(|e| format!("response serialization error: {e}"))
}

pub fn parse_sglang_response(fixture: &RequestFixture) -> GenerateResponse {
    serde_json::from_value(fixture.sglang_response.clone())
        .unwrap_or_else(|e| panic!("fixture sglang_response should match GenerateResponse: {e}"))
}

pub fn output_logprobs_for_response(response: &GenerateResponse) -> Vec<f64> {
    assert_eq!(
        response.output_ids.len(),
        response.meta_info.output_token_logprobs.len(),
        "sglang_response output_ids and output_token_logprobs length mismatch"
    );

    response
        .output_ids
        .iter()
        .zip(response.meta_info.output_token_logprobs.iter())
        .map(|(&output_id, (logprob, logprob_token_id, _))| {
            assert_eq!(
                output_id, *logprob_token_id,
                "sglang_response output_token_logprobs token id does not match output_ids"
            );
            *logprob
        })
        .collect()
}

fn training_sequences_for_fixtures(fixtures: &[RequestFixture]) -> Vec<training::TrainingSequence> {
    const FIXTURE_GROUP_ID: &str = "fixture";
    let mut conversations = ConversationStore::default();

    for fixture in fixtures {
        let request: CreateChatCompletionRequest = serde_json::from_value(fixture.request.clone())
            .unwrap_or_else(|e| {
                panic!("fixture request should match CreateChatCompletionRequest: {e}")
            });
        let state = load_model(&request.model, noop_backend());
        let (messages, tools) = chat::normalize_request_for_matching(&request)
            .unwrap_or_else(|e| panic!("fixture request should normalize: {e}"));
        let response = parse_sglang_response(fixture);
        let output_logprobs = output_logprobs_for_response(&response);
        let output_text = decode_tokens(&request.model, &response.output_ids, true)
            .unwrap_or_else(|e| panic!("fixture output should decode: {e}"));
        let mut parsed_output = parse_tool_calls(&output_text, state.tool_call_format, true);
        if let Some(finish_reason) = response
            .meta_info
            .finish_reason
            .as_ref()
            .and_then(chat::sglang_finish_reason_override)
        {
            parsed_output.finish_reason = finish_reason;
        }
        let output_resumable = response
            .meta_info
            .finish_reason
            .as_ref()
            .is_none_or(|reason| !reason.is_length());

        let metadata = || ConversationMetadata {
            group_id: FIXTURE_GROUP_ID.to_string(),
            model: request.model.clone(),
            tools: tools.clone(),
            tool_call_format: state.tool_call_format,
        };
        let turn = |input_messages, input_tokens| CompletedConversationTurn {
            input_messages,
            input_tokens,
            output_messages: parsed_output.messages.clone(),
            output_tokens: response.output_ids.clone(),
            logprobs: output_logprobs.clone(),
            routed_experts: response
                .meta_info
                .routed_experts
                .as_deref()
                .map(decode_fixture_routed_experts),
            weight_version: response.meta_info.weight_version.clone(),
            output_resumable,
            timestamp: FIXTURE_CREATED as u64,
        };

        let matched = conversations.find_longest_prefix(
            FIXTURE_GROUP_ID,
            &request.model,
            tools.as_ref(),
            state.tool_call_format,
            &messages,
        );

        if let Some(matched) = matched {
            let suffix_messages = messages.suffix_from(matched.prefix_len);
            if !suffix_messages.is_empty()
                && !fixture_suffix_starts_after_replayable_prefix(&suffix_messages)
            {
                conversations.start_conversation(
                    metadata(),
                    turn(messages.clone(), fixture.input_tokens.clone()),
                );
                continue;
            }

            let suffix_tokens = if suffix_messages.is_empty() {
                Vec::new()
            } else {
                assert!(
                    fixture.input_tokens.starts_with(&matched.tokens),
                    "fixture input tokens should replay the normalized message prefix"
                );
                fixture.input_tokens[matched.tokens.len()..].to_vec()
            };
            if !conversations.append_turn(matched.id, turn(suffix_messages, suffix_tokens)) {
                conversations.start_conversation(
                    metadata(),
                    turn(messages.clone(), fixture.input_tokens.clone()),
                );
            }
        } else {
            conversations.start_conversation(
                metadata(),
                turn(messages.clone(), fixture.input_tokens.clone()),
            );
        }
    }

    training::sequences_for_group(&conversations, FIXTURE_GROUP_ID)
}

fn decode_fixture_routed_experts(routed_experts: &str) -> Vec<i32> {
    routed_experts::decode_to_ids(routed_experts)
        .unwrap_or_else(|e| panic!("fixture routed_experts should decode as int32 ids: {e}"))
}

fn fixture_suffix_starts_after_replayable_prefix(messages: &NormalizedChatMessages) -> bool {
    messages
        .as_slice()
        .first()
        .is_some_and(|message| matches!(message.role, NormalizedRole::User | NormalizedRole::Tool))
}

pub fn training_json(_case: &str, fixtures: &[RequestFixture]) -> serde_json::Value {
    let sequences = training_sequences_for_fixtures(fixtures);
    serde_json::to_value(training::TrainingSequencesResponse { sequences }).unwrap()
}
