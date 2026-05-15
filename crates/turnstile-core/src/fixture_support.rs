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

#[derive(Clone)]
enum FixtureTrainingSegment {
    Input {
        tokens: Vec<u32>,
    },
    Output {
        tokens: Vec<u32>,
        logprobs: Vec<f64>,
    },
}

#[derive(Clone)]
struct FixtureTrainingNode {
    parent: Option<usize>,
    children: Vec<usize>,
    segment: FixtureTrainingSegment,
    routed_experts: Option<String>,
    weight_version: Option<String>,
    resumable: bool,
}

#[derive(Default)]
struct FixtureTrainingTree {
    roots: Vec<usize>,
    nodes: Vec<FixtureTrainingNode>,
}

impl FixtureTrainingTree {
    fn push_node(&mut self, parent: Option<usize>, node: FixtureTrainingNode) -> usize {
        let index = self.nodes.len();
        if let Some(parent) = parent {
            self.nodes[parent].children.push(index);
        } else {
            self.roots.push(index);
        }
        self.nodes.push(node);
        index
    }

    fn path_to_node(&self, index: usize) -> Vec<usize> {
        let mut path = Vec::new();
        let mut current = Some(index);
        while let Some(index) = current {
            path.push(index);
            current = self.nodes[index].parent;
        }
        path.reverse();
        path
    }

    fn tokens_for_path(&self, path: &[usize]) -> Vec<u32> {
        path.iter()
            .flat_map(|index| match &self.nodes[*index].segment {
                FixtureTrainingSegment::Input { tokens }
                | FixtureTrainingSegment::Output { tokens, .. } => tokens.as_slice(),
            })
            .copied()
            .collect()
    }

    fn path_is_resumable(&self, path: &[usize]) -> bool {
        path.iter().all(|index| self.nodes[*index].resumable)
    }

    fn find_longest_prefix(
        &self,
        input_tokens: &[u32],
        routed_experts: Option<&str>,
    ) -> Option<usize> {
        let mut best = None;
        let mut best_len = 0;

        for (index, node) in self.nodes.iter().enumerate() {
            if !fixture_routed_experts_extend_previous(
                node.routed_experts.as_deref(),
                routed_experts,
            ) {
                continue;
            }

            let path = self.path_to_node(index);
            if !self.path_is_resumable(&path) {
                continue;
            }
            let tokens = self.tokens_for_path(&path);
            if tokens.len() <= input_tokens.len()
                && input_tokens.starts_with(&tokens)
                && tokens.len() > best_len
            {
                best = Some(index);
                best_len = tokens.len();
            }
        }

        best
    }

    fn append_fixture(&mut self, fixture: &RequestFixture) {
        let response = parse_sglang_response(fixture);
        let output_logprobs = output_logprobs_for_response(&response);
        let matched = self.find_longest_prefix(
            &fixture.input_tokens,
            response.meta_info.routed_experts.as_deref(),
        );

        let output_parent = if let Some(index) = matched {
            let path = self.path_to_node(index);
            let overlap_len = self.tokens_for_path(&path).len();
            let new_input = fixture.input_tokens[overlap_len..].to_vec();

            if new_input.is_empty() {
                index
            } else {
                self.push_node(
                    Some(index),
                    FixtureTrainingNode {
                        parent: Some(index),
                        children: Vec::new(),
                        segment: FixtureTrainingSegment::Input { tokens: new_input },
                        routed_experts: self.nodes[index].routed_experts.clone(),
                        weight_version: None,
                        resumable: true,
                    },
                )
            }
        } else {
            self.push_node(
                None,
                FixtureTrainingNode {
                    parent: None,
                    children: Vec::new(),
                    segment: FixtureTrainingSegment::Input {
                        tokens: fixture.input_tokens.clone(),
                    },
                    routed_experts: None,
                    weight_version: None,
                    resumable: true,
                },
            )
        };

        let output_resumable = response
            .meta_info
            .finish_reason
            .as_ref()
            .is_none_or(|reason| !reason.is_length());
        self.push_node(
            Some(output_parent),
            FixtureTrainingNode {
                parent: Some(output_parent),
                children: Vec::new(),
                segment: FixtureTrainingSegment::Output {
                    tokens: response.output_ids,
                    logprobs: output_logprobs,
                },
                routed_experts: response.meta_info.routed_experts,
                weight_version: response.meta_info.weight_version,
                resumable: output_resumable,
            },
        );
    }

    fn leaf_paths(&self) -> Vec<Vec<usize>> {
        let mut paths = Vec::new();
        for root in &self.roots {
            self.collect_leaf_paths(*root, &mut Vec::new(), &mut paths);
        }
        paths
    }

    fn collect_leaf_paths(&self, index: usize, path: &mut Vec<usize>, paths: &mut Vec<Vec<usize>>) {
        path.push(index);
        if self.nodes[index].children.is_empty() {
            paths.push(path.clone());
        } else {
            for child in &self.nodes[index].children {
                self.collect_leaf_paths(*child, path, paths);
            }
        }
        path.pop();
    }

    fn sequence_for_path(&self, path: &[usize]) -> training::TrainingSequence {
        let mut tokens = Vec::new();
        let mut logprobs = Vec::new();
        let mut segment_info = Vec::new();
        let mut weight_versions = Vec::new();
        let mut offset = 0;
        let mut last_input_start = 0;

        for index in path {
            let node = &self.nodes[*index];
            match &node.segment {
                FixtureTrainingSegment::Input {
                    tokens: input_tokens,
                } => {
                    last_input_start = offset;
                    offset += input_tokens.len();
                    tokens.extend_from_slice(input_tokens);
                    logprobs.extend(std::iter::repeat_n(0.0, input_tokens.len()));
                    training::push_segment_info(&mut segment_info, false, input_tokens.len());
                }
                FixtureTrainingSegment::Output {
                    tokens: output_tokens,
                    logprobs: output_logprobs,
                } => {
                    push_weight_version_marker(
                        &mut weight_versions,
                        last_input_start,
                        node.weight_version.clone(),
                    );
                    offset += output_tokens.len();
                    tokens.extend_from_slice(output_tokens);
                    logprobs.extend_from_slice(output_logprobs);
                    training::push_segment_info(&mut segment_info, true, output_tokens.len());
                }
            }
        }

        training::TrainingSequence {
            tokens,
            logprobs,
            segment_info,
            weight_versions,
            routed_experts: path
                .last()
                .and_then(|index| self.nodes[*index].routed_experts.clone()),
        }
    }

    fn sequences(&self) -> Vec<training::TrainingSequence> {
        self.leaf_paths()
            .into_iter()
            .map(|path| self.sequence_for_path(&path))
            .collect()
    }
}

fn training_sequences_for_fixtures(fixtures: &[RequestFixture]) -> Vec<training::TrainingSequence> {
    let mut tree = FixtureTrainingTree::default();
    for fixture in fixtures {
        tree.append_fixture(fixture);
    }
    tree.sequences()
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
