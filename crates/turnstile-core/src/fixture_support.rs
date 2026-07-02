use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;

use async_openai::types::chat::{CreateChatCompletionRequest, FinishReason, StopConfiguration};
use serde::{Deserialize, Serialize};

use crate::backend::{self, Backend};
use crate::conversation::{CompletedConversationTurn, ConversationMetadata, ConversationStore};
use crate::error::AppError;
use crate::output::{ResponseParseContext, parse_tool_calls};
use crate::routed_experts::{self, RoutedExpertsMode};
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
    FixtureModelConfig {
        alias: "qwen3_vl_2b_instruct",
        hf_id: "Qwen/Qwen3-VL-2B-Instruct",
    },
    FixtureModelConfig {
        alias: "qwen3_vl_32b_thinking",
        hf_id: "Qwen/Qwen3-VL-32B-Thinking",
    },
    FixtureModelConfig {
        alias: "glm4_5_air",
        hf_id: "zai-org/GLM-4.5-Air",
    },
];

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct FixtureSettings {
    pub return_routed_experts: bool,
    pub routed_experts_mode: RoutedExpertsMode,
    pub multimodal_training_payload: training::MultimodalTrainingPayloadMode,
    pub response_parser: crate::ResponseParser,
}

#[derive(Clone, Deserialize, Serialize)]
pub struct RequestFixture {
    pub request: serde_json::Value,
    pub response: serde_json::Value,
    pub input_tokens: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub image_data: Vec<String>,
    pub sglang_response: serde_json::Value,
}

pub struct LoadedRequestFixture {
    pub number: usize,
    pub name: String,
    pub path: PathBuf,
    pub fixture: RequestFixture,
    pub request: CreateChatCompletionRequest,
}

pub struct FixtureCase {
    pub name: String,
    pub dir: PathBuf,
    pub settings: FixtureSettings,
    pub requests: Vec<LoadedRequestFixture>,
}

impl FixtureCase {
    pub fn model(&self) -> &str {
        &self.requests[0].request.model
    }
}

struct NoopBackend;

impl Backend for NoopBackend {
    fn generate<'a>(
        &'a self,
        _req: &'a GenerateRequest,
        _routing_key: &'a str,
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

pub fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tokenization")
}

pub fn load_cached_tokenizer(model: &str) -> tokenizers::Tokenizer {
    crate::load_tokenizer(model)
}

pub fn load_fixture_settings(case_dir: &Path) -> FixtureSettings {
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

pub fn request_fixture_number(path: &Path) -> Option<usize> {
    let file_name = path.file_name()?.to_str()?;
    file_name
        .strip_prefix("request_")?
        .strip_suffix(".json")?
        .parse()
        .ok()
}

pub fn request_fixture_paths(case_dir: &Path) -> Vec<(usize, PathBuf)> {
    let mut paths: Vec<_> = std::fs::read_dir(case_dir)
        .unwrap_or_else(|e| panic!("cannot read fixture dir {}: {e}", case_dir.display()))
        .filter_map(|entry| {
            let path = entry.unwrap().path();
            request_fixture_number(&path).map(|n| (n, path))
        })
        .collect();
    paths.sort_by_key(|(n, _)| *n);
    paths
}

pub fn validate_request_sequence(case: &str, paths: &[(usize, PathBuf)]) {
    assert!(!paths.is_empty(), "[{case}] missing request_1.json");
    for (idx, (number, _)) in paths.iter().enumerate() {
        assert_eq!(
            *number,
            idx + 1,
            "[{case}] request_N.json files must be contiguous starting at request_1.json"
        );
    }
}

pub fn load_request_fixture(case: &str, number: usize, path: PathBuf) -> LoadedRequestFixture {
    let name = path.file_stem().unwrap().to_string_lossy().into_owned();
    let fixture: RequestFixture = serde_json::from_str(
        &std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("[{case}/{name}] reading fixture: {e}")),
    )
    .unwrap_or_else(|e| panic!("[{case}/{name}] parsing fixture: {e}"));
    let request: CreateChatCompletionRequest = serde_json::from_value(fixture.request.clone())
        .unwrap_or_else(|e| panic!("[{case}/{name}] parsing request: {e}"));
    assert!(
        request.stream != Some(true),
        "[{case}/{name}] streaming fixtures are not supported"
    );
    LoadedRequestFixture {
        number,
        name,
        path,
        fixture,
        request,
    }
}

pub fn load_request_fixtures(case: &str, case_dir: &Path) -> Vec<LoadedRequestFixture> {
    let paths = request_fixture_paths(case_dir);
    validate_request_sequence(case, &paths);
    paths
        .into_iter()
        .map(|(number, path)| load_request_fixture(case, number, path))
        .collect()
}

pub fn load_fixture_case(case_dir: PathBuf) -> FixtureCase {
    let case = case_dir.file_name().unwrap().to_string_lossy().into_owned();
    let settings = load_fixture_settings(&case_dir);
    let requests = load_request_fixtures(&case, &case_dir);
    let model = requests[0].request.model.clone();

    model_config_for_model(&model)
        .unwrap_or_else(|| panic!("[{case}] unknown fixture model {model}"));
    for turn in &requests {
        assert_eq!(
            turn.request.model, model,
            "[{case}/{}] all requests in a fixture case must use the same model",
            turn.name
        );
    }

    FixtureCase {
        name: case,
        dir: case_dir,
        settings,
        requests,
    }
}

pub fn load_fixture_cases(root: &Path, only_case: Option<&str>) -> Vec<FixtureCase> {
    let mut case_dirs: Vec<_> = std::fs::read_dir(root)
        .unwrap_or_else(|e| panic!("cannot read fixtures dir {}: {e}", root.display()))
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .filter(|path| {
            only_case.is_none_or(|wanted| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name == wanted)
            })
        })
        .collect();
    case_dirs.sort();

    let cases: Vec<_> = case_dirs.into_iter().map(load_fixture_case).collect();
    if let Some(only_case) = only_case {
        assert!(
            !cases.is_empty(),
            "fixture case {only_case:?} was not found in {}",
            root.display()
        );
    }
    cases
}

pub fn backend_url_for_alias(alias: &str) -> String {
    let alias_key = format!("BACKEND_URL_{}", alias.to_uppercase());
    std::env::var(alias_key)
        .or_else(|_| std::env::var("BACKEND_URL"))
        .unwrap_or_else(|_| "http://localhost:30000".to_string())
}

pub fn write_pretty_json(path: &Path, value: &impl Serialize, label: &str) {
    std::fs::write(path, serde_json::to_string_pretty(value).unwrap() + "\n")
        .unwrap_or_else(|e| panic!("{label}: writing {}: {e}", path.display()));
}

pub fn write_request_fixture(path: &Path, fixture: &RequestFixture) {
    write_pretty_json(path, fixture, "request fixture");
}

pub fn request_text_path(case_dir: &Path, request_name: &str) -> PathBuf {
    case_dir.join(format!("{request_name}.txt"))
}

pub fn decoded_fixture_text(model: &str, fixture: &RequestFixture) -> Result<String, String> {
    let response = parse_sglang_response(fixture);
    let mut combined = fixture.input_tokens.clone();
    combined.extend_from_slice(&response.output_ids);
    decode_tokens(model, &combined, false)
}

pub fn write_decoded_fixture_text(
    case_dir: &Path,
    request_name: &str,
    model: &str,
    fixture: &RequestFixture,
) {
    let decoded = decoded_fixture_text(model, fixture)
        .unwrap_or_else(|e| panic!("[{}] decoding combined tokens: {e}", request_name));
    let path = request_text_path(case_dir, request_name);
    std::fs::write(&path, decoded)
        .unwrap_or_else(|e| panic!("[{request_name}] writing {}: {e}", path.display()));
}

pub fn write_training_fixture(
    case_dir: &Path,
    case: &str,
    fixtures: &[RequestFixture],
    settings: FixtureSettings,
) {
    let training = training_json(case, fixtures, settings);
    write_pretty_json(
        &case_dir.join("training.json"),
        &training,
        "training fixture",
    );
}

pub fn scaffold_request_fixture(request: serde_json::Value) -> RequestFixture {
    RequestFixture {
        request,
        response: serde_json::Value::Object(serde_json::Map::new()),
        input_tokens: Vec::new(),
        image_data: Vec::new(),
        sglang_response: serde_json::Value::Object(serde_json::Map::new()),
    }
}

pub fn request_fixture_path(case_dir: &Path, number: usize) -> PathBuf {
    case_dir.join(format!("request_{number}.json"))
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
    let group_id = crate::GroupId(FIXTURE_GROUP_ID.to_string());
    let (messages, tools) = chat::serialize_request_for_template(&state, &group_id, req)?;
    // Render the way production does (one message at a time) so regenerated
    // fixtures match the live pipeline. The regenerator's /tokenize check still
    // holds: it compares the local and sglang tokenizations of this same prompt
    // string, not the render strategy.
    let (prompt, input_tokens, _) =
        chat::render_incrementally_and_tokenize(&state, "", false, &messages, tools.as_ref())?;
    Ok((prompt, input_tokens))
}

/// Render a turn's prompt the way Turnstile actually serves it: by replaying the
/// previous fixture turns into a conversation and matching the longest prefix,
/// then rendering only the new suffix. This preserves the exact generated tokens
/// of earlier turns instead of re-rendering history statelessly — which matters
/// for models like GLM-4.5 whose template injects an empty `<think></think>`
/// block when rendering a historical assistant message from structured fields.
pub fn render_prompt_and_tokens_for_regeneration(
    previous_fixtures: &[RequestFixture],
    settings: FixtureSettings,
    req: &CreateChatCompletionRequest,
) -> Result<(String, Vec<u32>), AppError> {
    let state = load_model(&req.model, noop_backend());
    let group_id = crate::GroupId(FIXTURE_GROUP_ID.to_string());
    let (messages, match_tools) = chat::normalize_request_for_matching(&state, &group_id, req)?;
    let (_, template_tools) = chat::serialize_request_for_template(&state, &group_id, req)?;

    let mut conversations = ConversationStore::default();
    for fixture in previous_fixtures {
        append_fixture_turn_to_conversations(&mut conversations, &state, fixture, settings);
    }

    // Match against the fixtures-derived conversation store, then run the exact
    // same stateful prompt assembly the production server uses. Sharing
    // `stateful_input_from_match` guarantees regenerated fixtures are produced by
    // the same code that serves them, so they cannot silently drift.
    let matched = conversations.find_longest_prefix(
        FIXTURE_GROUP_ID,
        &req.model,
        match_tools.as_ref(),
        state.model_chat_format,
        settings.response_parser,
        &messages,
    );
    let stateful_input =
        chat::stateful_input_from_match(&state, matched, &messages, template_tools.as_ref())?;
    Ok((stateful_input.prompt, stateful_input.input_ids))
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
    let image_data = image_data_for_chat(req);
    let backend_input_ids = if image_data.is_empty() {
        input_tokens
    } else {
        let state = load_model(&req.model, noop_backend());
        chat::input_ids_for_backend(&state, &input_tokens, true)
            .unwrap_or_else(|e| panic!("building fixture backend input ids: {e}"))
    };

    GenerateRequest {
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
        return_routed_experts: settings.return_routed_experts,
        image_data,
    }
}

pub fn image_data_for_chat(req: &CreateChatCompletionRequest) -> Vec<String> {
    let messages = serde_json::to_value(&req.messages)
        .unwrap_or_else(|e| panic!("serializing fixture request messages: {e}"));
    let Some(messages) = messages.as_array() else {
        return Vec::new();
    };
    let mut image_data = Vec::new();
    for message in messages {
        let Some(parts) = message
            .get("content")
            .and_then(|content| content.as_array())
        else {
            continue;
        };
        for part in parts {
            if part.get("type").and_then(|value| value.as_str()) != Some("image_url") {
                continue;
            }
            let Some(url) = part
                .get("image_url")
                .and_then(|image_url| image_url.get("url"))
                .and_then(|url| url.as_str())
            else {
                continue;
            };
            image_data.push(url.to_string());
        }
    }
    image_data
}

pub fn expected_response(
    case: &str,
    number: usize,
    req: &CreateChatCompletionRequest,
    input_tokens: &[u32],
    sglang_response: &GenerateResponse,
    settings: FixtureSettings,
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
    let matched_stop = if matches!(
        settings.response_parser,
        crate::ResponseParser::QwenSglang | crate::ResponseParser::Glm45Sglang
    ) {
        sglang_response
            .meta_info
            .finish_reason
            .as_ref()
            .and_then(chat::sglang_matched_stop)
    } else {
        None
    };
    chat::non_stream_response_value(
        chat::build_response_at(
            response_id(case, number),
            &req.model,
            FIXTURE_CREATED,
            &text,
            input_tokens.len() as u32,
            output_tokens.len() as u32,
            settings.response_parser,
            req.tools.as_deref(),
            req.tool_choice.as_ref(),
            true,
            finish_reason_override,
        ),
        matched_stop.as_ref(),
        req.tools.as_deref(),
    )
    .map_err(|e| format!("response serialization error: {e}"))
}

pub fn parse_sglang_response(fixture: &RequestFixture) -> GenerateResponse {
    serde_json::from_value(fixture.sglang_response.clone())
        .unwrap_or_else(|e| panic!("fixture sglang_response should match GenerateResponse: {e}"))
}

pub fn output_logprobs_for_response_checked(
    response: &GenerateResponse,
) -> Result<Vec<f64>, String> {
    if response.output_ids.len() != response.meta_info.output_token_logprobs.len() {
        return Err(format!(
            "sglang_response output_ids length {} does not match output_token_logprobs length {}",
            response.output_ids.len(),
            response.meta_info.output_token_logprobs.len()
        ));
    }

    let mut logprobs = Vec::with_capacity(response.output_ids.len());
    for (&output_id, (logprob, logprob_token_id, _)) in response
        .output_ids
        .iter()
        .zip(response.meta_info.output_token_logprobs.iter())
    {
        if output_id != *logprob_token_id {
            return Err(format!(
                "sglang_response output_token_logprobs token id {logprob_token_id} does not match output_ids token id {output_id}"
            ));
        }
        logprobs.push(*logprob);
    }

    Ok(logprobs)
}

pub fn output_logprobs_for_response(response: &GenerateResponse) -> Vec<f64> {
    output_logprobs_for_response_checked(response)
        .unwrap_or_else(|e| panic!("invalid fixture sglang_response logprobs: {e}"))
}

const FIXTURE_GROUP_ID: &str = "fixture";

/// Replay a single recorded fixture turn into `conversations`, matching it onto
/// the longest existing prefix (so multi-turn cases reuse the prior turn's
/// exact generated tokens rather than re-rendering history statelessly).
fn append_fixture_turn_to_conversations(
    conversations: &mut ConversationStore,
    state: &crate::AppState,
    fixture: &RequestFixture,
    settings: FixtureSettings,
) {
    let group_id = crate::GroupId(FIXTURE_GROUP_ID.to_string());
    let request: CreateChatCompletionRequest = serde_json::from_value(fixture.request.clone())
        .unwrap_or_else(|e| {
            panic!("fixture request should match CreateChatCompletionRequest: {e}")
        });
    let (messages, tools) = chat::normalize_request_for_matching(state, &group_id, &request)
        .unwrap_or_else(|e| panic!("fixture request should normalize: {e}"));
    let response = parse_sglang_response(fixture);
    let output_logprobs = output_logprobs_for_response(&response);
    let output_text = decode_tokens(&request.model, &response.output_ids, true)
        .unwrap_or_else(|e| panic!("fixture output should decode: {e}"));
    let mut parsed_output = parse_tool_calls(
        &output_text,
        ResponseParseContext {
            response_parser: settings.response_parser,
            tools: request.tools.as_deref(),
            tool_choice: request.tool_choice.as_ref(),
            history_tool_calls_count: 0,
            seeded: true,
        },
    );
    let finish_reason_override = response
        .meta_info
        .finish_reason
        .as_ref()
        .and_then(chat::sglang_finish_reason_override);
    if let Some(finish_reason) = finish_reason_override {
        parsed_output.finish_reason = finish_reason;
    }
    let output_resumable = true;
    let output_needs_assistant_close =
        matches!(finish_reason_override.as_ref(), Some(FinishReason::Length));

    let metadata = || ConversationMetadata {
        group_id: FIXTURE_GROUP_ID.to_string(),
        model: request.model.clone(),
        tools: tools.clone(),
        model_chat_format: state.model_chat_format,
        response_parser: settings.response_parser,
    };
    let turn = |input_messages, input_tokens| CompletedConversationTurn {
        input_messages,
        input_tokens,
        input_processed_multimodal_data: Vec::new(),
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
        output_needs_assistant_close,
        timestamp: FIXTURE_CREATED as u64,
    };

    let matched = conversations.find_longest_prefix(
        FIXTURE_GROUP_ID,
        &request.model,
        tools.as_ref(),
        state.model_chat_format,
        settings.response_parser,
        &messages,
    );

    if let Some(matched) = matched {
        let suffix_messages = messages.suffix_from(matched.prefix_len);
        let suffix_tokens = if suffix_messages.is_empty() {
            Vec::new()
        } else {
            assert!(
                fixture.input_tokens.starts_with(&matched.tokens),
                "fixture input tokens should replay the normalized message prefix"
            );
            fixture.input_tokens[matched.tokens.len()..].to_vec()
        };
        if !conversations.append_turn_with_routed_experts_mode(
            matched.id,
            turn(suffix_messages, suffix_tokens),
            settings.routed_experts_mode,
        ) {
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

fn training_sequences_for_fixtures(
    fixtures: &[RequestFixture],
    settings: FixtureSettings,
) -> Vec<training::TrainingSequence> {
    let mut conversations = ConversationStore::default();
    let model = fixtures
        .first()
        .and_then(|fixture| fixture.request.get("model"))
        .and_then(|model| model.as_str())
        .expect("fixture set should include at least one request with a model");
    let state = load_model(model, noop_backend());

    for fixture in fixtures {
        append_fixture_turn_to_conversations(&mut conversations, &state, fixture, settings);
    }

    training::sequences_for_group(
        &conversations,
        FIXTURE_GROUP_ID,
        &state.image_store,
        settings.multimodal_training_payload,
    )
    .unwrap_or_else(|e| panic!("fixture training sequences should build: {e}"))
}

fn decode_fixture_routed_experts(routed_experts: &str) -> Vec<i32> {
    routed_experts::decode_to_ids(routed_experts)
        .unwrap_or_else(|e| panic!("fixture routed_experts should decode as int32 ids: {e}"))
}

pub fn training_json(
    _case: &str,
    fixtures: &[RequestFixture],
    settings: FixtureSettings,
) -> serde_json::Value {
    let sequences = training_sequences_for_fixtures(fixtures, settings);
    serde_json::to_value(training::TrainingSequencesResponse { sequences }).unwrap()
}
