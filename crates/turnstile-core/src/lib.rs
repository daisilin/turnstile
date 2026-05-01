mod audit;
mod chat;
mod error;
mod server;
mod sglang;
pub mod training;

use std::env;
use std::sync::{Arc, Mutex};

use axum::extract::Path;
use axum::http::Request;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::{Router, http::StatusCode, middleware, routing::{get, post}};
use serde::Serialize;
use tower_http::trace::{DefaultMakeSpan, DefaultOnResponse, TraceLayer};
use tracing::{Instrument, Level};

pub use server::{ServerConfig, ServerHandle};

fn backend_url_from_env() -> String {
    env::var("BACKEND_URL").unwrap_or_else(|_| "http://localhost:30000".to_string())
}

fn listen_addr() -> String {
    env::var("TURNSTILE_LISTEN_ADDR").unwrap_or_else(|_| "0.0.0.0:8080".to_string())
}

fn model_name() -> String {
    env::var("MODEL_NAME").expect("MODEL_NAME must be set")
}

fn audit_enabled() -> bool {
    env::var("TURNSTILE_AUDIT")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn audit_log_path() -> std::path::PathBuf {
    env::var("TURNSTILE_AUDIT_LOG")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from("turnstile-audit.jsonl"))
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

#[derive(Clone)]
pub(crate) struct AppState {
    pub(crate) tokenizer: Arc<tokenizers::Tokenizer>,
    pub(crate) chat_template: Arc<minijinja::Environment<'static>>,
    pub(crate) request_log: Arc<Mutex<Vec<RequestRecord>>>,
    pub(crate) backend_url: String,
    pub(crate) http_client: reqwest::Client,
    pub(crate) audit_config: Option<Arc<audit::AuditConfig>>,
}

fn load_hf_chat_template(model: &str) -> String {
    let api = hf_hub::api::sync::Api::new().expect("failed to create HF Hub API");
    let repo = api.model(model.to_string());
    let config_path = repo
        .get("tokenizer_config.json")
        .expect("failed to download tokenizer_config.json");
    let config_str =
        std::fs::read_to_string(&config_path).expect("failed to read tokenizer_config.json");
    let config: serde_json::Value =
        serde_json::from_str(&config_str).expect("invalid tokenizer_config.json");
    config["chat_template"]
        .as_str()
        .expect("chat_template not found in tokenizer_config.json")
        .to_string()
}

// Python Jinja2's tojson uses `json.dumps(sort_keys=True)` which defaults to
// separators (", ", ": "). minijinja's built-in tojson uses serde_json's compact
// format with no spaces. This custom filter matches Python's behavior so that
// HuggingFace chat templates render identically.
fn python_tojson(value: minijinja::Value) -> Result<minijinja::Value, minijinja::Error> {
    struct PythonJsonFormatter;

    impl serde_json::ser::Formatter for PythonJsonFormatter {
        fn begin_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
            w.write_all(b": ")
        }
        fn begin_array_value<W: ?Sized + std::io::Write>(
            &mut self,
            w: &mut W,
            first: bool,
        ) -> std::io::Result<()> {
            if first { Ok(()) } else { w.write_all(b", ") }
        }
        fn begin_object_key<W: ?Sized + std::io::Write>(
            &mut self,
            w: &mut W,
            first: bool,
        ) -> std::io::Result<()> {
            if first { Ok(()) } else { w.write_all(b", ") }
        }
    }

    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PythonJsonFormatter);
    serde::Serialize::serialize(&value, &mut ser).map_err(|e| {
        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, "cannot serialize to JSON")
            .with_source(e)
    })?;
    let s = String::from_utf8(buf).map_err(|e| {
        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, "invalid UTF-8")
            .with_source(e)
    })?;
    Ok(minijinja::Value::from_safe_string(s))
}

fn load_hf_model(model: &str, backend_url: String) -> AppState {
    tracing::info!("loading tokenizer for {model}...");

    let tokenizer = tokenizers::Tokenizer::from_pretrained(model, None)
        .expect("failed to load tokenizer");

    let template_str = load_hf_chat_template(model);

    let mut env = minijinja::Environment::new();
    env.add_filter("tojson", python_tojson);
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );
    env.add_template_owned("chat".to_string(), template_str)
        .expect("failed to compile chat template");

    let audit_config = if audit_enabled() {
        let cfg = audit::AuditConfig {
            log_path: audit_log_path(),
        };
        tracing::info!(path = %cfg.log_path.display(), "tokenization audit enabled");
        Some(Arc::new(cfg))
    } else {
        tracing::info!("tokenization audit disabled");
        None
    };

    AppState {
        tokenizer: Arc::new(tokenizer),
        chat_template: Arc::new(env),
        request_log: Arc::new(Mutex::new(Vec::new())),
        backend_url,
        http_client: reqwest::Client::new(),
        audit_config,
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
    Path(group_id): Path<String>,
    mut request: Request<axum::body::Body>,
    next: Next,
) -> Response {
    if !is_valid_group_id(&group_id) {
        tracing::warn!(group_id = %group_id, "rejected invalid group_id");
        return error::AppError::BadRequest(format!("invalid group id: {group_id}"))
            .into_response();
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
        .nest(
            "/group/{group_id}",
            api_routes().layer(middleware::from_fn(extract_group_id)),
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
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    let config = ServerConfig {
        backend_url: backend_url_from_env(),
        model: model_name(),
        listen_addr: listen_addr(),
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

    const MODEL: &str = "Qwen/Qwen2.5-0.5B-Instruct";

    #[test]
    fn load_tokenizer_and_template() {
        let state = load_hf_model(MODEL, "http://localhost:30000".into());
        state
            .chat_template
            .get_template("chat")
            .expect("chat template should be loaded");
    }

    #[test]
    fn render_chat_template() {
        let state = load_hf_model(MODEL, "http://localhost:30000".into());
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
        let state = load_hf_model(MODEL, "http://localhost:30000".into());
        let text = "Hello, world!";
        let encoding = state.tokenizer.encode(text, false).unwrap();
        let ids = encoding.get_ids();
        assert!(!ids.is_empty());
        let decoded = state.tokenizer.decode(ids, true).unwrap();
        assert_eq!(decoded, text);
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
        let state = load_hf_model(MODEL, "http://localhost:30000".into());
        let mut messages = serde_json::json!([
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
            }
        ]);
        chat::prepare_messages_for_template(&mut messages);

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
        let state = load_hf_model(MODEL, "http://localhost:30000".into());
        let mut messages = serde_json::json!([
            {"role": "user", "content": "What's the weather?"}
        ]);
        chat::prepare_messages_for_template(&mut messages);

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
        let state = load_hf_model(MODEL, "http://localhost:30000".into());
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

    #[test]
    fn render_parallel_tool_calls() {
        let state = load_hf_model(MODEL, "http://localhost:30000".into());
        let mut messages = serde_json::json!([
            {"role": "user", "content": "Weather in SF and NYC?"},
            {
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
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "72°F"
            },
            {
                "role": "tool",
                "tool_call_id": "call_2",
                "content": "65°F"
            }
        ]);
        chat::prepare_messages_for_template(&mut messages);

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
