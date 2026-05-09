use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use async_openai::types::chat::{CreateChatCompletionRequest, StopConfiguration};
use serde::{Deserialize, Serialize};

use crate::backend::{self, Backend};
use crate::error::AppError;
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
    output_tokens: &[u32],
) -> Result<serde_json::Value, String> {
    let state = load_model(&req.model, noop_backend());
    let text = state
        .tokenizer
        .decode(output_tokens, true)
        .map_err(|e| format!("decode error: {e}"))?;
    serde_json::to_value(chat::build_response_at(
        response_id(case, number),
        &req.model,
        FIXTURE_CREATED,
        &text,
        input_tokens.len() as u32,
        output_tokens.len() as u32,
        state.tool_call_format,
        true,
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

fn push_weight_version_marker(
    weight_versions: &mut Vec<(usize, String)>,
    offset: usize,
    weight_version: Option<String>,
) {
    let Some(weight_version) = weight_version else {
        return;
    };
    if weight_versions
        .last()
        .is_none_or(|(_, previous)| previous != &weight_version)
    {
        weight_versions.push((offset, weight_version));
    }
}

fn sequence_for_fixture(fixture: &RequestFixture) -> training::TrainingSequence {
    let response = parse_sglang_response(fixture);
    let output_logprobs = output_logprobs_for_response(&response);
    let input_len = fixture.input_tokens.len();
    let output_len = response.output_ids.len();
    let mut tokens = Vec::with_capacity(input_len + output_len);
    tokens.extend_from_slice(&fixture.input_tokens);
    tokens.extend_from_slice(&response.output_ids);
    let mut logprobs = vec![0.0; input_len];
    logprobs.extend_from_slice(&output_logprobs);
    let mut mask = vec![false; input_len];
    mask.extend(std::iter::repeat_n(true, output_len));
    let mut weight_versions = Vec::new();
    push_weight_version_marker(
        &mut weight_versions,
        0,
        response.meta_info.weight_version.clone(),
    );
    training::TrainingSequence {
        tokens,
        logprobs,
        mask,
        weight_versions,
        routed_experts: response.meta_info.routed_experts,
    }
}

fn training_sequences_for_fixtures(fixtures: &[RequestFixture]) -> Vec<training::TrainingSequence> {
    let mut sequences: Vec<training::TrainingSequence> = Vec::new();
    for fixture in fixtures {
        let response = parse_sglang_response(fixture);
        let output_logprobs = output_logprobs_for_response(&response);
        let merge_idx = sequences.iter().position(|previous| {
            fixture.input_tokens.starts_with(&previous.tokens)
                && fixture_routed_experts_extend_previous(
                    previous.routed_experts.as_deref(),
                    response.meta_info.routed_experts.as_deref(),
                )
        });
        if let Some(idx) = merge_idx {
            let previous = &mut sequences[idx];
            let overlap_len = previous.tokens.len();
            let new_input = &fixture.input_tokens[overlap_len..];
            push_weight_version_marker(
                &mut previous.weight_versions,
                overlap_len,
                response.meta_info.weight_version.clone(),
            );
            previous.tokens.extend_from_slice(new_input);
            previous
                .logprobs
                .extend(std::iter::repeat_n(0.0, new_input.len()));
            previous
                .mask
                .extend(std::iter::repeat_n(false, new_input.len()));
            previous.tokens.extend_from_slice(&response.output_ids);
            previous.logprobs.extend_from_slice(&output_logprobs);
            previous
                .mask
                .extend(std::iter::repeat_n(true, response.output_ids.len()));
            previous.routed_experts = response.meta_info.routed_experts;
        } else {
            sequences.push(sequence_for_fixture(fixture));
        }
    }
    sequences
}

fn decode_fixture_routed_experts(routed_experts: &str) -> Vec<i32> {
    routed_experts::decode_to_ids(routed_experts)
        .unwrap_or_else(|e| panic!("fixture routed_experts should decode as int32 ids: {e}"))
}

fn fixture_routed_experts_extend_previous(previous: Option<&str>, incoming: Option<&str>) -> bool {
    let previous = previous.map(decode_fixture_routed_experts);
    let incoming = incoming.map(decode_fixture_routed_experts);
    routed_experts::incoming_extends_previous(previous.as_deref(), incoming.as_deref())
}

pub fn training_json(_case: &str, fixtures: &[RequestFixture]) -> serde_json::Value {
    let sequences = training_sequences_for_fixtures(fixtures);
    serde_json::to_value(training::TrainingSequencesResponse { sequences }).unwrap()
}
