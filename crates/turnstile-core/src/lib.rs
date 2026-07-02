pub mod backend;
mod chat;
mod conversation;
pub mod error;
#[doc(hidden)]
pub mod fixture_support;
mod groups;
mod image_store;
mod normalized;
mod output;
mod processor;
mod python_compat;
mod routed_experts;
mod server;
pub mod sglang;
mod template;
mod tool_calls;
pub mod training;

use std::collections::VecDeque;
use std::env;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::Path;
use axum::extract::State;
use axum::http::Request;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::{
    Router,
    http::StatusCode,
    middleware,
    routing::{get, post},
};
use serde::Serialize;
use tower_http::trace::{DefaultMakeSpan, DefaultOnResponse, TraceLayer};
use tracing::{Instrument, Level};

pub use backend::Backend;
pub use error::AppError;
pub use groups::GroupMetadata;
pub use routed_experts::RoutedExpertsMode;
pub use server::{ServerConfig, ServerHandle};
pub use sglang::{GenerateRequest, GenerateResponse, MetaInfo, SamplingParams, SglangFinishReason};
pub use tool_calls::ResponseParser;
pub use training::MultimodalTrainingPayloadMode;

const DEFAULT_MAX_TOKENS: u32 = 32;

fn backend_url_from_env() -> String {
    env::var("BACKEND_URL").unwrap_or_else(|_| "http://localhost:30000".to_string())
}

fn listen_addr() -> String {
    env::var("TURNSTILE_LISTEN_ADDR").unwrap_or_else(|_| "0.0.0.0:8080".to_string())
}

fn model_name() -> String {
    env::var("MODEL_NAME").expect("MODEL_NAME must be set")
}

fn request_log_path() -> Option<std::path::PathBuf> {
    env::var("TURNSTILE_REQUEST_LOG")
        .ok()
        .map(std::path::PathBuf::from)
}

fn default_max_tokens_from_env() -> u32 {
    env::var("TURNSTILE_DEFAULT_MAX_TOKENS")
        .map(|value| {
            value
                .parse::<u32>()
                .ok()
                .filter(|tokens| *tokens > 0)
                .unwrap_or_else(|| {
                    panic!("TURNSTILE_DEFAULT_MAX_TOKENS must be a positive integer")
                })
        })
        .unwrap_or(DEFAULT_MAX_TOKENS)
}

fn env_flag(name: &str) -> bool {
    env::var(name).is_ok_and(|value| {
        matches!(
            value.to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

fn return_routed_experts_from_env() -> bool {
    env_flag("TURNSTILE_RETURN_ROUTED_EXPERTS")
}

fn routed_experts_mode_from_env() -> routed_experts::RoutedExpertsMode {
    env::var("TURNSTILE_ROUTED_EXPERTS_MODE")
        .map(|value| {
            value
                .parse()
                .unwrap_or_else(|e| panic!("invalid TURNSTILE_ROUTED_EXPERTS_MODE: {e}"))
        })
        .unwrap_or_default()
}

fn sglang_group_cache_namespace_from_env() -> bool {
    env_flag("TURNSTILE_SGLANG_GROUP_CACHE_NAMESPACE")
}

fn response_parser_from_env() -> ResponseParser {
    env::var("TURNSTILE_RESPONSE_PARSER")
        .map(|value| {
            value
                .parse()
                .unwrap_or_else(|e: String| panic!("TURNSTILE_RESPONSE_PARSER: {e}"))
        })
        .unwrap_or_default()
}

#[derive(Clone, Debug)]
struct GroupId(String);

#[derive(Clone, Debug, Serialize)]
pub struct RequestRecord {
    pub group_id: String,
    pub model: String,
    pub input_tokens: Vec<u32>,
    pub output_tokens: Vec<u32>,
    pub logprobs: Vec<f64>,
    pub timestamp: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct ResponseMetadata {
    pub(crate) id: String,
    pub(crate) created: u32,
}

#[derive(Clone)]
pub(crate) struct AppState {
    pub(crate) tokenizer: Arc<tokenizers::Tokenizer>,
    pub(crate) chat_template: Arc<minijinja::Environment<'static>>,
    pub(crate) groups: Arc<Mutex<groups::GroupStore>>,
    pub(crate) conversations: Arc<Mutex<conversation::ConversationStore>>,
    pub(crate) image_store: Arc<image_store::ImageStore>,
    pub(crate) processor: Option<Arc<processor::MultimodalProcessor>>,
    pub(crate) backend: Arc<dyn backend::Backend>,
    pub(crate) model_chat_format: output::ModelChatFormat,
    pub(crate) response_parser: ResponseParser,
    pub(crate) return_routed_experts: bool,
    pub(crate) routed_experts_mode: routed_experts::RoutedExpertsMode,
    pub(crate) multimodal_training_payload: training::MultimodalTrainingPayloadMode,
    pub(crate) request_log_path: Option<std::path::PathBuf>,
    pub(crate) response_metadata: Option<Arc<Mutex<VecDeque<ResponseMetadata>>>>,
    pub(crate) max_model_len: u32,
    pub(crate) default_max_tokens: u32,
}

fn is_local_path(model: &str) -> bool {
    model.starts_with('/')
}

const HF_RETRY_DELAYS: &[Duration] = &[
    Duration::from_secs(1),
    Duration::from_secs(5),
    Duration::from_secs(15),
    Duration::from_secs(30),
    Duration::from_secs(60),
];

fn is_retryable_hf_error(error: &impl std::fmt::Display) -> bool {
    let error = error.to_string();
    error.contains("429") || error.contains("Too Many Requests")
}

fn retry_hf_delay(attempt: usize) {
    let delay = HF_RETRY_DELAYS[attempt];
    tracing::warn!(
        attempt = attempt + 1,
        delay_secs = delay.as_secs(),
        "HF Hub request was rate limited; retrying"
    );
    std::thread::sleep(delay);
}

fn hf_token_from_env() -> Option<String> {
    ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"]
        .into_iter()
        .find_map(|name| {
            env::var(name)
                .ok()
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
        })
}

fn hf_api() -> hf_hub::api::sync::Api {
    let mut builder = hf_hub::api::sync::ApiBuilder::from_env()
        .with_progress(false)
        .with_retries(3);
    if let Some(token) = hf_token_from_env() {
        builder = builder.with_token(Some(token));
    }
    builder.build().expect("failed to create HF Hub API")
}

fn get_hf_model_file(model: &str, filename: &str) -> std::path::PathBuf {
    let api = hf_api();
    let repo = api.model(model.to_string());
    for attempt in 0..HF_RETRY_DELAYS.len() {
        match repo.get(filename) {
            Ok(path) => return path,
            Err(error) if is_retryable_hf_error(&error) && attempt + 1 < HF_RETRY_DELAYS.len() => {
                retry_hf_delay(attempt);
            }
            Err(error) => panic!("failed to download {filename}: {error}"),
        }
    }
    unreachable!("HF retry loop always returns or panics")
}

fn load_tokenizer(model: &str) -> tokenizers::Tokenizer {
    let tokenizer_path = if is_local_path(model) {
        std::path::PathBuf::from(model).join("tokenizer.json")
    } else {
        get_hf_model_file(model, "tokenizer.json")
    };
    tokenizers::Tokenizer::from_file(&tokenizer_path).unwrap_or_else(|e| {
        panic!(
            "failed to load tokenizer from {}: {e}",
            tokenizer_path.display()
        )
    })
}

fn load_chat_template(model: &str) -> String {
    let model_path = std::path::PathBuf::from(model);
    let config_path = if is_local_path(model) {
        model_path.join("tokenizer_config.json")
    } else {
        get_hf_model_file(model, "tokenizer_config.json")
    };
    let config_str =
        std::fs::read_to_string(&config_path).expect("failed to read tokenizer_config.json");
    let config: serde_json::Value =
        serde_json::from_str(&config_str).expect("invalid tokenizer_config.json");
    if let Some(chat_template) = config["chat_template"].as_str() {
        return chat_template.to_string();
    }

    // Some models (e.g. GLM-4.5) ship their chat template as a standalone
    // chat_template.jinja file instead of embedding it in tokenizer_config.json.
    let template_path = if is_local_path(model) {
        model_path.join("chat_template.jinja")
    } else {
        get_hf_model_file(model, "chat_template.jinja")
    };
    std::fs::read_to_string(&template_path).unwrap_or_else(|e| {
        panic!(
            "chat_template not found in tokenizer_config.json and failed to read {}: {e}",
            template_path.display()
        )
    })
}

fn model_chat_format_for_model(model: &str, template: &str) -> output::ModelChatFormat {
    // Detect Qwen3 thinking models from the template, not just the model name:
    // Qwen3-VL contains "qwen3" but does not use the text Qwen3
    // reasoning_content / <think>...</think> template contract.
    let has_thinking = template.contains("message.reasoning_content is string")
        && template.contains("content.split('</think>')");
    if model.to_ascii_lowercase().contains("qwen3") && has_thinking {
        output::ModelChatFormat::Qwen3
    } else {
        output::ModelChatFormat::Qwen
    }
}

fn load_model(model: &str, backend: Arc<dyn backend::Backend>) -> AppState {
    load_model_with_options(
        model,
        backend,
        false,
        routed_experts::RoutedExpertsMode::default(),
        ResponseParser::default(),
    )
}

fn load_model_with_options(
    model: &str,
    backend: Arc<dyn backend::Backend>,
    return_routed_experts: bool,
    routed_experts_mode: routed_experts::RoutedExpertsMode,
    response_parser: ResponseParser,
) -> AppState {
    tracing::info!("loading tokenizer for {model}...");

    let tokenizer = load_tokenizer(model);
    let template_str = load_chat_template(model);
    let model_chat_format = model_chat_format_for_model(model, &template_str);
    let env = template::build_environment(template_str);
    let processor = processor::MultimodalProcessor::try_load(model)
        .unwrap_or_else(|e| panic!("failed to load multimodal processor for {model}: {e}"));

    let req_log_path = request_log_path();
    if let Some(ref p) = req_log_path {
        tracing::info!(path = %p.display(), "request logging enabled");
    }

    AppState {
        tokenizer: Arc::new(tokenizer),
        chat_template: Arc::new(env),
        groups: Arc::new(Mutex::new(groups::GroupStore::default())),
        conversations: Arc::new(Mutex::new(conversation::ConversationStore::default())),
        image_store: Arc::new(image_store::ImageStore::default()),
        processor,
        backend,
        model_chat_format,
        response_parser,
        return_routed_experts,
        routed_experts_mode,
        multimodal_training_payload: training::MultimodalTrainingPayloadMode::default(),
        request_log_path: req_log_path,
        response_metadata: None,
        max_model_len: u32::MAX,
        default_max_tokens: default_max_tokens_from_env(),
    }
}

fn is_valid_group_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
}

async fn extract_group_id(
    State(state): State<AppState>,
    Path(group_id): Path<String>,
    mut request: Request<axum::body::Body>,
    next: Next,
) -> Response {
    if !is_valid_group_id(&group_id) {
        tracing::warn!(group_id = %group_id, "rejected invalid group_id");
        return error::AppError::BadRequest(format!("invalid group id: {group_id}"))
            .into_response();
    }
    let exists = state
        .groups
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&group_id);
    if !exists {
        tracing::warn!(group_id = %group_id, "rejected unknown group_id");
        return error::AppError::NotFound(format!("unknown group id: {group_id}")).into_response();
    }
    let span = tracing::info_span!("group_request", group_id = %group_id);
    request.extensions_mut().insert(GroupId(group_id));
    next.run(request).instrument(span).await
}

fn api_routes() -> Router<AppState> {
    Router::new()
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route(
            "/v1/training/sequences",
            get(training::training_sequences).delete(training::delete_training_sequences),
        )
}

fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/create_group", post(groups::create_group))
        .nest(
            "/group/{group_id}",
            api_routes().layer(middleware::from_fn_with_state(
                state.clone(),
                extract_group_id,
            )),
        )
        .with_state(state)
        .layer(
            TraceLayer::new_for_http()
                .make_span_with(DefaultMakeSpan::new().level(Level::INFO))
                .on_response(DefaultOnResponse::new().level(Level::INFO)),
        )
}

pub async fn serve() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let config = ServerConfig {
        backend_url: backend_url_from_env(),
        model: model_name(),
        listen_addr: listen_addr(),
        return_routed_experts: return_routed_experts_from_env(),
        routed_experts_mode: routed_experts_mode_from_env(),
        sglang_group_cache_namespace: sglang_group_cache_namespace_from_env(),
        multimodal_training_payload: training::MultimodalTrainingPayloadMode::default(),
        response_parser: response_parser_from_env(),
    };
    let mut handle = ServerHandle::new(config);
    let addr = handle.start().await;
    tracing::info!("turnstile listening on {addr}");

    tokio::signal::ctrl_c().await.unwrap();
    tracing::info!("shutting down...");
    handle.stop().await;
}

async fn health() -> StatusCode {
    StatusCode::OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_openai::types::chat::CreateChatCompletionRequest;
    use std::collections::HashMap;
    use std::sync::OnceLock;

    const MODEL: &str = "Qwen/Qwen2.5-0.5B-Instruct";

    fn dummy_backend() -> Arc<dyn backend::Backend> {
        Arc::new(backend::SglangBackend {
            client: reqwest::Client::new(),
            url: "http://localhost:30000".to_string(),
            group_cache_namespace: false,
        })
    }

    #[derive(Clone)]
    struct CachedModelComponents {
        tokenizer: Arc<tokenizers::Tokenizer>,
        chat_template: Arc<minijinja::Environment<'static>>,
        processor: Option<Arc<processor::MultimodalProcessor>>,
        model_chat_format: output::ModelChatFormat,
    }

    static MODEL_COMPONENTS: OnceLock<Mutex<HashMap<String, CachedModelComponents>>> =
        OnceLock::new();

    fn cached_model_components(model: &str) -> CachedModelComponents {
        let cache = MODEL_COMPONENTS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(components) = cache.get(model) {
            return components.clone();
        }

        let state = load_model(model, dummy_backend());
        let components = CachedModelComponents {
            tokenizer: state.tokenizer,
            chat_template: state.chat_template,
            processor: state.processor,
            model_chat_format: state.model_chat_format,
        };
        cache.insert(model.to_string(), components.clone());
        components
    }

    fn load_test_model_with_options(
        model: &str,
        backend: Arc<dyn backend::Backend>,
        return_routed_experts: bool,
    ) -> AppState {
        let components = cached_model_components(model);
        AppState {
            tokenizer: components.tokenizer,
            chat_template: components.chat_template,
            groups: Arc::new(Mutex::new(groups::GroupStore::default())),
            conversations: Arc::new(Mutex::new(conversation::ConversationStore::default())),
            image_store: Arc::new(image_store::ImageStore::default()),
            processor: components.processor,
            backend,
            model_chat_format: components.model_chat_format,
            response_parser: ResponseParser::default(),
            return_routed_experts,
            routed_experts_mode: routed_experts::RoutedExpertsMode::default(),
            multimodal_training_payload: training::MultimodalTrainingPayloadMode::default(),
            request_log_path: request_log_path(),
            response_metadata: None,
            max_model_len: u32::MAX,
            default_max_tokens: DEFAULT_MAX_TOKENS,
        }
    }

    fn load_test_model(model: &str) -> AppState {
        load_test_model_with_options(model, dummy_backend(), false)
    }

    #[test]
    fn load_tokenizer_and_template() {
        let state = load_test_model(MODEL);
        state
            .chat_template
            .get_template("chat")
            .expect("chat template should be loaded");
    }

    #[test]
    fn render_chat_template() {
        let state = load_test_model(MODEL);
        let messages = serde_json::json!([
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"}
        ]);
        let tmpl = state.chat_template.get_template("chat").unwrap();
        let prompt = tmpl
            .render(minijinja::context! {
                messages => messages,
                add_generation_prompt => true,
            })
            .unwrap();
        assert_eq!(
            prompt,
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn tokenize_roundtrip() {
        let state = load_test_model(MODEL);
        let text = "Hello, world!";
        let encoding = state.tokenizer.encode(text, false).unwrap();
        let ids = encoding.get_ids();
        assert!(!ids.is_empty());
        let decoded = state.tokenizer.decode(ids, true).unwrap();
        assert_eq!(decoded, text);
    }

    #[test]
    fn model_chat_format_detection_uses_model_and_template() {
        let qwen3_thinking_template =
            "message.reasoning_content is string ... content.split('</think>')";
        let qwen_vl_template = "qwen vl template without text thinking markers";
        let cases = [
            (
                "Qwen/Qwen2.5-0.5B-Instruct",
                qwen3_thinking_template,
                ModelChatFormat::Qwen,
            ),
            (
                "Qwen/Qwen3-0.6B",
                qwen3_thinking_template,
                ModelChatFormat::Qwen3,
            ),
            (
                "Qwen/Qwen3-VL-2B-Instruct",
                qwen_vl_template,
                ModelChatFormat::Qwen,
            ),
            (
                "Other/ThinkingModel",
                qwen3_thinking_template,
                ModelChatFormat::Qwen,
            ),
        ];

        for (model, template, expected) in cases {
            assert_eq!(
                model_chat_format_for_model(model, template),
                expected,
                "{model} should map to {expected:?}"
            );
        }
    }

    #[test]
    fn deserialize_chat_request() {
        let json = serde_json::json!({
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "messages": [
                {"role": "user", "content": "Hi"}
            ],
            "max_tokens": 32
        });
        let req: CreateChatCompletionRequest =
            serde_json::from_value(json).expect("should deserialize");
        assert_eq!(req.model, "Qwen/Qwen2.5-0.5B-Instruct");
        assert_eq!(req.messages.len(), 1);
    }

    #[test]
    fn valid_group_ids() {
        assert!(is_valid_group_id("my_experiment_42"));
        assert!(is_valid_group_id("run-001.test"));
        assert!(is_valid_group_id("a"));
        assert!(!is_valid_group_id(""));
        assert!(!is_valid_group_id("../etc"));
        assert!(!is_valid_group_id("has spaces"));
        assert!(!is_valid_group_id("has/slash"));
        assert!(!is_valid_group_id(&"a".repeat(129)));
    }

    #[test]
    fn serialize_messages_for_template() {
        let json = serde_json::json!({
            "model": "test",
            "messages": [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Hi"}
            ]
        });
        let req: CreateChatCompletionRequest = serde_json::from_value(json).unwrap();
        let serialized = serde_json::to_value(&req.messages).unwrap();
        assert_eq!(
            serialized,
            serde_json::json!([
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Hi"}
            ])
        );
    }

    #[test]
    fn deserialize_tool_call_request() {
        let json = serde_json::json!({
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "messages": [
                {"role": "user", "content": "What's the weather in SF?"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "type": "function",
                        "id": "call_abc",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"location\":\"SF\"}"
                        }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_abc",
                    "content": "72°F and sunny"
                },
                {
                    "role": "assistant",
                    "content": "The weather in SF is 72°F and sunny."
                }
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"}
                        },
                        "required": ["location"]
                    }
                }
            }],
            "max_tokens": 32
        });
        let req: CreateChatCompletionRequest =
            serde_json::from_value(json).expect("should deserialize tool call request");
        assert_eq!(req.messages.len(), 4);
        assert!(req.tools.is_some());
        assert_eq!(req.tools.unwrap().len(), 1);
    }

    #[test]
    fn render_tool_call_conversation() {
        let state = load_test_model(MODEL);
        let mut messages = vec![
            serde_json::json!({"role": "user", "content": "What's the weather in SF?"}),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "type": "function",
                    "id": "call_abc",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"location\":\"SF\"}"
                    }
                }]
            }),
            serde_json::json!({
                "role": "tool",
                "tool_call_id": "call_abc",
                "content": "72°F and sunny"
            }),
        ];
        chat::prepare_messages_for_template(&mut messages, ModelChatFormat::Qwen);

        let tmpl = state.chat_template.get_template("chat").unwrap();
        let prompt = tmpl
            .render(minijinja::context! {
                messages => messages,
                add_generation_prompt => true,
            })
            .unwrap();

        assert!(
            prompt.contains("<tool_call>"),
            "should contain tool_call tags, got:\n{prompt}"
        );
        assert!(
            prompt.contains("\"name\": \"get_weather\""),
            "should contain function name in tool_call, got:\n{prompt}"
        );
        assert!(
            prompt.contains(r#""arguments": {"location":"SF"}"#)
                || prompt.contains(r#""arguments": {"location": "SF"}"#),
            "arguments should be a JSON object (not double-encoded string), got:\n{prompt}"
        );
        assert!(
            prompt.contains("<tool_response>"),
            "should contain tool_response tags, got:\n{prompt}"
        );
        assert!(
            prompt.contains("72°F and sunny"),
            "should contain tool response content, got:\n{prompt}"
        );
    }

    #[test]
    fn render_tool_call_with_tools_context() {
        let state = load_test_model(MODEL);
        let mut messages =
            vec![serde_json::json!({"role": "user", "content": "What's the weather?"})];
        chat::prepare_messages_for_template(&mut messages, ModelChatFormat::Qwen);

        let tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"}
                    },
                    "required": ["location"]
                }
            }
        }]);

        let tmpl = state.chat_template.get_template("chat").unwrap();
        let prompt = tmpl
            .render(minijinja::context! {
                messages => messages,
                tools => tools,
                add_generation_prompt => true,
            })
            .unwrap();

        assert!(
            prompt.contains("# Tools"),
            "system prompt should contain tools section, got:\n{prompt}"
        );
        assert!(
            prompt.contains("get_weather"),
            "system prompt should contain tool name, got:\n{prompt}"
        );
        assert!(
            prompt.contains("<tools>"),
            "system prompt should contain <tools> tags, got:\n{prompt}"
        );
    }

    #[test]
    fn tojson_uses_python_spacing() {
        let state = load_test_model(MODEL);
        let tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"}
                    },
                    "required": ["location"]
                }
            }
        }]);

        let messages = serde_json::json!([
            {"role": "user", "content": "What's the weather?"}
        ]);

        let tmpl = state.chat_template.get_template("chat").unwrap();
        let prompt = tmpl
            .render(minijinja::context! {
                messages => messages,
                tools => tools,
                add_generation_prompt => true,
            })
            .unwrap();

        // Python Jinja2's tojson uses spaces after : and , — verify we match
        assert!(
            prompt.contains(r#""type": "function"#),
            "tojson should use Python-style spacing (space after colon), got:\n{prompt}"
        );
        assert!(
            !prompt.contains(r#""type":"function"#),
            "tojson should not use compact JSON (no space after colon), got:\n{prompt}"
        );
    }

    #[test]
    fn normalize_tools_adds_strict_and_reorders_keys() {
        let mut tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"]
                }
            }
        }]);

        chat::normalize_tools_for_template(&mut tools);

        let func = &tools[0]["function"];
        let keys: Vec<&String> = func.as_object().unwrap().keys().collect();
        assert_eq!(
            keys,
            vec!["description", "name", "parameters", "strict"],
            "function keys should match sglang's pydantic model_dump order"
        );
        assert_eq!(func["strict"], false);
    }

    use crate::output::ModelChatFormat;

    struct ExpectedBackendCall {
        label: String,
        input_tokens: Vec<u32>,
        image_data: Vec<String>,
        sglang_response: GenerateResponse,
        return_routed_experts: bool,
    }

    struct FixtureBackend {
        calls: Mutex<VecDeque<ExpectedBackendCall>>,
        failures: Mutex<Vec<String>>,
    }

    impl FixtureBackend {
        fn new(calls: VecDeque<ExpectedBackendCall>) -> Self {
            Self {
                calls: Mutex::new(calls),
                failures: Mutex::new(Vec::new()),
            }
        }

        fn take_failures(&self) -> Vec<String> {
            std::mem::take(&mut *self.failures.lock().unwrap_or_else(|e| e.into_inner()))
        }

        fn remaining_calls(&self) -> usize {
            self.calls.lock().unwrap_or_else(|e| e.into_inner()).len()
        }
    }

    impl backend::Backend for FixtureBackend {
        fn generate<'a>(
            &'a self,
            req: &'a GenerateRequest,
            _routing_key: &'a str,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<GenerateResponse, AppError>> + Send + 'a>,
        > {
            Box::pin(async move {
                let Some(call) = self
                    .calls
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .pop_front()
                else {
                    let msg = "fixture backend received an unexpected /generate call".to_string();
                    self.failures
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(msg.clone());
                    return Err(AppError::Internal(msg));
                };

                if req.input_ids != call.input_tokens {
                    let div = call
                        .input_tokens
                        .iter()
                        .zip(req.input_ids.iter())
                        .position(|(a, b)| a != b)
                        .unwrap_or_else(|| call.input_tokens.len().min(req.input_ids.len()));
                    let start = div.saturating_sub(10);
                    let exp_end = (div + 10).min(call.input_tokens.len());
                    let act_end = (div + 10).min(req.input_ids.len());
                    let msg = format!(
                        "\n  fixture: {}\n    expected backend input: {} tokens\n    actual backend input:   {} tokens\n    first divergence at index {div}\n    expected[{start}..{exp_end}]: {:?}\n    actual[{start}..{act_end}]:   {:?}",
                        call.label,
                        call.input_tokens.len(),
                        req.input_ids.len(),
                        &call.input_tokens[start..exp_end],
                        &req.input_ids[start..act_end],
                    );
                    self.failures
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(msg);
                    return Err(AppError::Internal("fixture backend input mismatch".into()));
                }

                if req.image_data != call.image_data {
                    let msg = format!(
                        "\n  fixture: {}\n    expected backend image_data entries: {}\n    actual backend image_data entries:   {}",
                        call.label,
                        call.image_data.len(),
                        req.image_data.len(),
                    );
                    self.failures
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(msg);
                    return Err(AppError::Internal(
                        "fixture backend image_data mismatch".into(),
                    ));
                }

                if req.return_routed_experts != call.return_routed_experts {
                    let msg = format!(
                        "\n  fixture: {}\n    expected return_routed_experts={} but saw {}",
                        call.label, call.return_routed_experts, req.return_routed_experts
                    );
                    self.failures
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(msg);
                    return Err(AppError::Internal(
                        "fixture backend routed-experts setting mismatch".into(),
                    ));
                }

                Ok(call.sglang_response)
            })
        }

        fn abort_request<'a>(
            &'a self,
            _rid: &'a str,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'a>> {
            Box::pin(async {})
        }
    }

    async fn start_fixture_server(
        state: AppState,
    ) -> (
        String,
        tokio::sync::oneshot::Sender<()>,
        tokio::task::JoinHandle<()>,
    ) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let app = router(state);
        let task = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = shutdown_rx.await;
                })
                .await
                .unwrap();
        });
        (format!("http://{addr}"), shutdown_tx, task)
    }

    fn push_json_failure(
        failures: &mut Vec<String>,
        label: &str,
        kind: &str,
        expected: &serde_json::Value,
        actual: &serde_json::Value,
    ) {
        failures.push(format!(
            "\n  fixture: {label} ({kind} mismatch)\n    expected: {}\n    actual:   {}",
            serde_json::to_string_pretty(expected).unwrap(),
            serde_json::to_string_pretty(actual).unwrap(),
        ));
    }

    #[tokio::test]
    async fn tokenization_fixtures() {
        let dir = fixture_support::fixtures_dir();
        let mut failures: Vec<String> = Vec::new();
        let mut case_count = 0;
        let client = reqwest::Client::new();

        for fixture_case in fixture_support::load_fixture_cases(&dir, None) {
            let model = fixture_case.model().to_string();
            let case_dir = fixture_case.dir;
            let case = fixture_case.name;
            let settings = fixture_case.settings;
            let turns = fixture_case.requests;

            for turn in &turns {
                let sglang_response = fixture_support::parse_sglang_response(&turn.fixture);
                fixture_support::output_logprobs_for_response(&sglang_response);
                if settings.return_routed_experts {
                    assert!(
                        sglang_response
                            .meta_info
                            .routed_experts
                            .as_ref()
                            .is_some_and(|s| !s.is_empty()),
                        "[{case}/{}] settings.json enables return_routed_experts, but fixture sglang_response has no routed_experts",
                        turn.name
                    );
                }
            }

            let backend_calls = turns
                .iter()
                .map(|turn| {
                    let sglang_response = fixture_support::parse_sglang_response(&turn.fixture);
                    let generate_request = fixture_support::generate_request_for_chat(
                        &turn.request,
                        turn.fixture.input_tokens.clone(),
                        settings,
                    );
                    ExpectedBackendCall {
                        label: format!("{case}/{}", turn.name),
                        input_tokens: generate_request.input_ids,
                        image_data: generate_request.image_data,
                        sglang_response,
                        return_routed_experts: settings.return_routed_experts,
                    }
                })
                .collect();
            let backend = Arc::new(FixtureBackend::new(backend_calls));
            let mut state = load_test_model_with_options(
                &model,
                backend.clone(),
                settings.return_routed_experts,
            );
            state.routed_experts_mode = settings.routed_experts_mode;
            state.multimodal_training_payload = settings.multimodal_training_payload;
            state.response_parser = settings.response_parser;
            let case_has_images = turns
                .iter()
                .any(|turn| !fixture_support::image_data_for_chat(&turn.request).is_empty());
            if case_has_images && state.processor.is_none() {
                eprintln!(
                    "[{case}] skipping multimodal fixture case because no multimodal processor is loaded"
                );
                continue;
            }

            for turn in &turns {
                let sglang_response = fixture_support::parse_sglang_response(&turn.fixture);
                let mut combined = turn.fixture.input_tokens.clone();
                combined.extend_from_slice(&sglang_response.output_ids);
                let decoded = state
                    .tokenizer
                    .decode(&combined, false)
                    .unwrap_or_else(|e| panic!("[{case}/{}] decoding tokens: {e}", turn.name));
                let txt_path = case_dir.join(format!("{}.txt", turn.name));
                let expected_txt = std::fs::read_to_string(&txt_path)
                    .unwrap_or_else(|e| panic!("[{case}/{}] reading decoded txt: {e}", turn.name));
                if decoded != expected_txt {
                    failures.push(format!(
                        "\n  fixture: {case}/{} (txt mismatch)\n    expected {}:\n    <<<<<\n{expected_txt}\n    >>>>>\n    actual decode(input_tokens ++ output_tokens):\n    <<<<<\n{decoded}\n    >>>>>",
                        turn.name,
                        txt_path.display(),
                    ));
                }
            }

            let metadata = Arc::new(Mutex::new(
                turns
                    .iter()
                    .map(|turn| ResponseMetadata {
                        id: fixture_support::response_id(&case, turn.number),
                        created: fixture_support::FIXTURE_CREATED,
                    })
                    .collect::<VecDeque<_>>(),
            ));
            state.response_metadata = Some(metadata.clone());

            let (base_url, shutdown_tx, server_task) = start_fixture_server(state).await;
            let create_response = client
                .post(format!("{base_url}/v1/create_group"))
                .json(&serde_json::json!({
                    "max_trajectory_tokens": null
                }))
                .send()
                .await
                .unwrap_or_else(|e| panic!("[{case}] create group request failed: {e}"));
            let status = create_response.status();
            let body = create_response
                .text()
                .await
                .unwrap_or_else(|e| panic!("[{case}] reading create group body: {e}"));
            assert_eq!(
                status,
                reqwest::StatusCode::OK,
                "[{case}] create group failed: {body}"
            );
            let create_data: serde_json::Value = serde_json::from_str(&body)
                .unwrap_or_else(|e| panic!("[{case}] parsing create group json: {e}\n{body}"));
            let group_id = create_data["group_id"]
                .as_str()
                .unwrap_or_else(|| panic!("[{case}] create group response missing group_id"));

            for turn in &turns {
                case_count += 1;
                let label = format!("{case}/{}", turn.name);
                let response = client
                    .post(format!("{base_url}/group/{group_id}/v1/chat/completions"))
                    .json(&turn.fixture.request)
                    .send()
                    .await
                    .unwrap_or_else(|e| panic!("[{label}] chat request failed: {e}"));
                let status = response.status();
                let body = response
                    .text()
                    .await
                    .unwrap_or_else(|e| panic!("[{label}] reading response body: {e}"));
                if status != reqwest::StatusCode::OK {
                    failures.push(format!(
                        "\n  fixture: {label}\n    expected HTTP 200, got {status}\n    body: {body}"
                    ));
                    continue;
                }
                let actual: serde_json::Value = serde_json::from_str(&body)
                    .unwrap_or_else(|e| panic!("[{label}] parsing response json: {e}\n{body}"));
                if actual != turn.fixture.response {
                    push_json_failure(
                        &mut failures,
                        &label,
                        "chat response",
                        &turn.fixture.response,
                        &actual,
                    );
                }
            }

            let training_response = client
                .get(format!("{base_url}/group/{group_id}/v1/training/sequences"))
                .send()
                .await
                .unwrap_or_else(|e| panic!("[{case}] training request failed: {e}"));
            let status = training_response.status();
            let body = training_response
                .text()
                .await
                .unwrap_or_else(|e| panic!("[{case}] reading training body: {e}"));
            if status != reqwest::StatusCode::OK {
                failures.push(format!(
                    "\n  fixture: {case}/training.json\n    expected HTTP 200, got {status}\n    body: {body}"
                ));
            } else {
                let actual: serde_json::Value = serde_json::from_str(&body)
                    .unwrap_or_else(|e| panic!("[{case}] parsing training json: {e}\n{body}"));
                let expected_path = case_dir.join("training.json");
                let expected: serde_json::Value = serde_json::from_str(
                    &std::fs::read_to_string(&expected_path)
                        .unwrap_or_else(|e| panic!("[{case}] reading training.json: {e}")),
                )
                .unwrap_or_else(|e| panic!("[{case}] parsing training.json: {e}"));
                if actual != expected {
                    push_json_failure(&mut failures, &case, "training", &expected, &actual);
                }
            }

            failures.extend(backend.take_failures());
            let remaining_calls = backend.remaining_calls();
            if remaining_calls != 0 {
                failures.push(format!(
                    "\n  fixture: {case}\n    fixture backend has {remaining_calls} unused response(s)"
                ));
            }
            let remaining_metadata = metadata.lock().unwrap_or_else(|e| e.into_inner()).len();
            if remaining_metadata != 0 {
                failures.push(format!(
                    "\n  fixture: {case}\n    response metadata queue has {remaining_metadata} unused value(s)"
                ));
            }

            let _ = shutdown_tx.send(());
            server_task.await.unwrap();
        }

        assert!(
            case_count > 0,
            "no request_N.json fixtures found in {}",
            dir.display()
        );
        assert!(
            failures.is_empty(),
            "tokenization fixture failures ({}):{}",
            failures.len(),
            failures.join("")
        );
    }

    const QWEN3_THINKING_MODEL: &str = "Qwen/Qwen3-0.6B";

    fn normalized(messages: Vec<serde_json::Value>) -> normalized::NormalizedChatMessages {
        normalized::NormalizedChatMessages::from(messages)
    }

    // Seam handling: appending a suffix onto an already-rendered prefix string
    // (the matched-replay path) must extend it cleanly, with no doubled generation
    // prompt or dropped separator at the join. The prefix here is the bare
    // conversation-so-far (ending after the prior assistant turn, no trailing
    // generation prompt), exactly as the stored prefix tokens decode in production.
    #[test]
    fn incremental_append_extends_prefix_cleanly() {
        let state = load_test_model(MODEL);
        // From scratch: the full conversation rendered one message at a time.
        let full = normalized(vec![
            serde_json::json!({"role": "system", "content": "S"}),
            serde_json::json!({"role": "user", "content": "Q1"}),
            serde_json::json!({"role": "assistant", "content": "A1"}),
            serde_json::json!({"role": "user", "content": "Q2"}),
        ]);
        let (from_scratch, _, _) =
            chat::render_incrementally_and_tokenize(&state, "", false, &full, None).unwrap();

        // The stored prefix decodes to the conversation through the prior assistant
        // turn (no trailing generation prompt). Append the new user turn onto it.
        let prefix_prompt = "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\nA1<|im_end|>\n";
        let suffix = normalized(vec![serde_json::json!({"role": "user", "content": "Q2"})]);
        let (appended_suffix, _, _) =
            chat::render_incrementally_and_tokenize(&state, prefix_prompt, false, &suffix, None)
                .unwrap();
        let appended = format!("{prefix_prompt}{appended_suffix}");

        assert_eq!(
            appended, from_scratch,
            "append onto stored prefix diverged from a from-scratch render"
        );
    }

    // A from-scratch render with no explicit system message must still inject the
    // template's default system block (the anchor path would discard it, so the
    // first message is rendered in true leading position).
    #[test]
    fn incremental_from_scratch_preserves_leading_system() {
        let state = load_test_model(MODEL);
        let messages = normalized(vec![serde_json::json!({"role": "user", "content": "Hi"})]);
        let (prompt, _, _) =
            chat::render_incrementally_and_tokenize(&state, "", false, &messages, None).unwrap();
        assert!(
            prompt.contains("You are Qwen"),
            "from-scratch render dropped the default system block:\n{prompt}"
        );
    }

    // The reason for this whole change: a windowed history where a historical
    // assistant turn carries reasoning. One-at-a-time rendering keeps it in
    // trailing position so the Qwen3 thinking template does not strip its <think>.
    #[test]
    fn incremental_from_scratch_preserves_historical_thinking() {
        let state = load_test_model(QWEN3_THINKING_MODEL);
        let messages = normalized(vec![
            serde_json::json!({"role": "system", "content": "You are a helpful assistant."}),
            serde_json::json!({"role": "user", "content": "What is 2+2?"}),
            serde_json::json!({
                "role": "assistant",
                "content": "<think>\nfour times ten\n</think>\nIt is 40."
            }),
            serde_json::json!({"role": "user", "content": "Now subtract 5."}),
        ]);

        let (incremental, _, _) =
            chat::render_incrementally_and_tokenize(&state, "", false, &messages, None).unwrap();
        assert!(
            incremental.contains("four times ten"),
            "incremental render stripped historical reasoning:\n{incremental}"
        );
    }

    // One-at-a-time rendering does not merge consecutive tool responses (each lands
    // in its own block). Documents the accepted divergence from sglang's merge.
    #[test]
    fn incremental_does_not_merge_consecutive_tool_messages() {
        let state = load_test_model(MODEL);
        let messages = normalized(vec![
            serde_json::json!({"role": "user", "content": "weather?"}),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"type": "function", "id": "c1", "function": {"name": "get", "arguments": "{}"}},
                    {"type": "function", "id": "c2", "function": {"name": "get", "arguments": "{}"}}
                ]
            }),
            serde_json::json!({"role": "tool", "tool_call_id": "c1", "content": "72F"}),
            serde_json::json!({"role": "tool", "tool_call_id": "c2", "content": "65F"}),
        ]);
        let (prompt, _, _) =
            chat::render_incrementally_and_tokenize(&state, "", false, &messages, None).unwrap();
        // Two separate tool-response blocks => two openers for them. The whole
        // prompt has the system+user opener plus one per tool response.
        assert_eq!(
            prompt.matches("<tool_response>").count(),
            2,
            "expected two tool_response blocks:\n{prompt}"
        );
        assert!(
            prompt.contains("</tool_response><|im_end|>\n<|im_start|>user\n<tool_response>"),
            "consecutive tool responses should render as separate blocks:\n{prompt}"
        );
    }

    #[test]
    fn multimodal_tokenization_fixtures_cover_all_payload_modes() {
        let mut modes = Vec::new();
        for fixture_case in
            fixture_support::load_fixture_cases(&fixture_support::fixtures_dir(), None)
        {
            let has_images = fixture_case
                .requests
                .iter()
                .any(|turn| !fixture_support::image_data_for_chat(&turn.request).is_empty());
            if !has_images {
                continue;
            }

            let mode = fixture_case.settings.multimodal_training_payload.as_str();
            if !modes.contains(&mode) {
                modes.push(mode);
            }
        }

        modes.sort_unstable();
        assert_eq!(
            modes,
            vec![
                "processed_image_data_only",
                "raw_and_processed_image_data",
                "raw_image_data_only",
            ],
        );
    }

    #[test]
    fn render_parallel_tool_calls() {
        let state = load_test_model(MODEL);
        let mut messages = vec![
            serde_json::json!({"role": "user", "content": "Weather in SF and NYC?"}),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call_1",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"location\":\"SF\"}"
                        }
                    },
                    {
                        "type": "function",
                        "id": "call_2",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"location\":\"NYC\"}"
                        }
                    }
                ]
            }),
            serde_json::json!({
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "72°F"
            }),
            serde_json::json!({
                "role": "tool",
                "tool_call_id": "call_2",
                "content": "65°F"
            }),
        ];
        chat::prepare_messages_for_template(&mut messages, ModelChatFormat::Qwen);

        let tmpl = state.chat_template.get_template("chat").unwrap();
        let prompt = tmpl
            .render(minijinja::context! {
                messages => messages,
                add_generation_prompt => true,
            })
            .unwrap();

        let tool_call_count = prompt.matches("<tool_call>").count();
        assert_eq!(
            tool_call_count, 2,
            "should render two tool calls, got:\n{prompt}"
        );

        let tool_response_count = prompt.matches("<tool_response>").count();
        assert_eq!(
            tool_response_count, 2,
            "should render two tool responses, got:\n{prompt}"
        );
    }
}
