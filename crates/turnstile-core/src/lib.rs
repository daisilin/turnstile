mod audit;
mod chat;
mod error;
mod output;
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

fn request_log_path() -> Option<std::path::PathBuf> {
    env::var("TURNSTILE_REQUEST_LOG").ok().map(std::path::PathBuf::from)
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
    pub(crate) request_log_path: Option<std::path::PathBuf>,
}

fn is_local_path(model: &str) -> bool {
    model.starts_with('/')
}

fn load_chat_template(model: &str) -> String {
    let config_path = if is_local_path(model) {
        std::path::PathBuf::from(model).join("tokenizer_config.json")
    } else {
        let api = hf_hub::api::sync::Api::new().expect("failed to create HF Hub API");
        let repo = api.model(model.to_string());
        repo.get("tokenizer_config.json")
            .expect("failed to download tokenizer_config.json")
    };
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

fn load_model(model: &str, backend_url: String) -> AppState {
    tracing::info!("loading tokenizer for {model}...");

    let tokenizer = if is_local_path(model) {
        let tokenizer_path = std::path::Path::new(model).join("tokenizer.json");
        tokenizers::Tokenizer::from_file(&tokenizer_path)
            .unwrap_or_else(|e| panic!("failed to load tokenizer from {}: {e}", tokenizer_path.display()))
    } else {
        tokenizers::Tokenizer::from_pretrained(model, None)
            .expect("failed to load tokenizer")
    };

    let template_str = load_chat_template(model);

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

    let req_log_path = request_log_path();
    if let Some(ref p) = req_log_path {
        tracing::info!(path = %p.display(), "request logging enabled");
    }

    AppState {
        tokenizer: Arc::new(tokenizer),
        chat_template: Arc::new(env),
        request_log: Arc::new(Mutex::new(Vec::new())),
        backend_url,
        http_client: reqwest::Client::new(),
        audit_config,
        request_log_path: req_log_path,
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
        let state = load_model(MODEL, "http://localhost:30000".into());
        state
            .chat_template
            .get_template("chat")
            .expect("chat template should be loaded");
    }

    #[test]
    fn render_chat_template() {
        let state = load_model(MODEL, "http://localhost:30000".into());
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
        let state = load_model(MODEL, "http://localhost:30000".into());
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
        let state = load_model(MODEL, "http://localhost:30000".into());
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
        let state = load_model(MODEL, "http://localhost:30000".into());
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
        let state = load_model(MODEL, "http://localhost:30000".into());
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

    // Alias used in fixture filenames (tokens.<alias>.json, tokens.<alias>.txt)
    // mapped to the HuggingFace model id. Add new entries when extending
    // fixtures to cover additional models.
    const MODEL_ALIASES: &[(&str, &str)] = &[
        ("qwen2_5_0_5b_instruct", "Qwen/Qwen2.5-0.5B-Instruct"),
    ];

    fn resolve_model_alias(alias: &str) -> &'static str {
        MODEL_ALIASES
            .iter()
            .find_map(|(a, m)| (*a == alias).then_some(*m))
            .unwrap_or_else(|| panic!("unknown model alias '{alias}'; update MODEL_ALIASES"))
    }

    fn fixtures_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tokenization")
    }

    // Walks tests/fixtures/tokenization/<case>/ — each case has a request.json
    // and one or more tokens.<alias>.json files. Each tokens file contains
    // {"input_tokens": [...], "output_tokens": [...]}. The companion
    // tokens.<alias>.txt is a human-readable detokenization of input++output.
    //
    // This test renders the request through turnstile's pipeline and diffs the
    // input token IDs against the fixture. It also verifies that the .txt
    // matches decode(input_tokens ++ output_tokens).
    //
    // To add a case: drop a new directory with request.json, then run
    //   cargo test -p turnstile-core regenerate_tokenization_fixtures -- --ignored --nocapture
    // with sglang running on $BACKEND_URL (default http://localhost:30000).
    #[test]
    fn tokenization_fixtures() {
        use std::collections::HashMap;
        let dir = fixtures_dir();
        let mut states: HashMap<&'static str, AppState> = HashMap::new();
        let mut failures: Vec<String> = Vec::new();
        let mut case_count = 0;

        for entry in std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("cannot read fixtures dir {}: {e}", dir.display()))
        {
            let path = entry.unwrap().path();
            if !path.is_dir() {
                continue;
            }
            let case = path.file_name().unwrap().to_string_lossy().into_owned();

            let request_str = std::fs::read_to_string(path.join("request.json"))
                .unwrap_or_else(|e| panic!("[{case}] reading request.json: {e}"));
            let req: CreateChatCompletionRequest = serde_json::from_str(&request_str)
                .unwrap_or_else(|e| panic!("[{case}] parsing request.json: {e}"));

            let token_files = find_token_files(&path);
            if token_files.is_empty() {
                failures.push(format!(
                    "\n  fixture: {case}\n    no tokens.<alias>.json files found — run: cargo test -p turnstile-core regenerate_tokenization_fixtures -- --ignored --nocapture",
                ));
                continue;
            }
            for tokens_path in token_files {
                let alias = token_file_alias(&tokens_path);
                let model = resolve_model_alias(&alias);
                let state = states
                    .entry(model)
                    .or_insert_with(|| load_model(model, "http://localhost:30000".into()));

                let fixture: TokensFixture = serde_json::from_str(
                    &std::fs::read_to_string(&tokens_path)
                        .unwrap_or_else(|e| panic!("[{case}/{alias}] reading tokens: {e}")),
                )
                .unwrap_or_else(|e| panic!("[{case}/{alias}] parsing tokens: {e}"));

                let (messages, tools) =
                    chat::serialize_request_for_template(&req).expect("serialize failed");
                let (prompt, actual) =
                    chat::render_and_tokenize(state, &messages, tools.as_ref())
                        .expect("render failed");
                case_count += 1;

                if actual != fixture.input_tokens {
                    let div = fixture.input_tokens
                        .iter()
                        .zip(actual.iter())
                        .position(|(a, b)| a != b)
                        .unwrap_or_else(|| fixture.input_tokens.len().min(actual.len()));
                    let start = div.saturating_sub(10);
                    let exp_end = (div + 10).min(fixture.input_tokens.len());
                    let act_end = (div + 10).min(actual.len());
                    failures.push(format!(
                        "\n  fixture: {case} [{alias}]\n    expected: {} tokens\n    actual:   {} tokens\n    first divergence at index {div}\n    expected[{start}..{exp_end}]: {:?}\n    actual[{start}..{act_end}]:   {:?}\n    rendered prompt:\n    <<<<<\n{prompt}\n    >>>>>",
                        fixture.input_tokens.len(),
                        actual.len(),
                        &fixture.input_tokens[start..exp_end],
                        &actual[start..act_end],
                    ));
                }

                // Verify the .txt companion matches a detokenization of
                // input_tokens ++ output_tokens.
                let txt_path = std::path::PathBuf::from(
                    tokens_path.to_string_lossy().trim_end_matches(".json").to_string() + ".txt",
                );
                let expected_txt = std::fs::read_to_string(&txt_path)
                    .unwrap_or_else(|e| panic!("[{case}/{alias}] reading {}: {e}", txt_path.display()));
                let mut combined = fixture.input_tokens.clone();
                combined.extend_from_slice(&fixture.output_tokens);
                let decoded = state
                    .tokenizer
                    .decode(&combined, false)
                    .unwrap_or_else(|e| panic!("[{case}/{alias}] decoding tokens: {e}"));
                if decoded != expected_txt {
                    failures.push(format!(
                        "\n  fixture: {case} [{alias}] (txt mismatch)\n    tokens.<alias>.txt does not match decode(input_tokens ++ output_tokens).\n    Regenerate with: cargo test -p turnstile-core regenerate_tokenization_fixtures -- --ignored\n    expected (.txt contents):\n    <<<<<\n{expected_txt}\n    >>>>>\n    actual (decoded tokens):\n    <<<<<\n{decoded}\n    >>>>>",
                    ));
                }
            }
        }

        assert!(case_count > 0, "no fixture/alias pairs found in {}", dir.display());
        assert!(
            failures.is_empty(),
            "tokenization fixture failures ({}):{}",
            failures.len(),
            failures.join("")
        );
    }

    // Verifies a multi-turn invariant for fixture conversations:
    // if request x produces response y, then a follow-up request z built as
    // x.messages + y.choices[0].message + followups.json append_messages must
    // render tokens whose prefix is x's input tokens plus y's output tokens.
    #[test]
    fn tokenization_followup_prefix_fixtures() {
        use std::collections::HashMap;
        let dir = fixtures_dir();
        let mut states: HashMap<&'static str, AppState> = HashMap::new();
        let mut failures: Vec<String> = Vec::new();
        let mut case_count = 0;

        for entry in std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("cannot read fixtures dir {}: {e}", dir.display()))
        {
            let path = entry.unwrap().path();
            if !path.is_dir() {
                continue;
            }
            let case = path.file_name().unwrap().to_string_lossy().into_owned();
            let followups_path = path.join("followups.json");
            if !followups_path.exists() {
                continue;
            }

            let request_value: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(path.join("request.json"))
                    .unwrap_or_else(|e| panic!("[{case}] reading request.json: {e}")),
            )
            .unwrap_or_else(|e| panic!("[{case}] parsing request.json: {e}"));
            let response_value: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(path.join("response.json"))
                    .unwrap_or_else(|e| panic!("[{case}] reading response.json: {e}")),
            )
            .unwrap_or_else(|e| panic!("[{case}] parsing response.json: {e}"));
            let assistant_message = response_value
                .pointer("/choices/0/message")
                .unwrap_or_else(|| panic!("[{case}] response.json missing choices[0].message"))
                .clone();
            let followups: Vec<FollowupFixture> = serde_json::from_str(
                &std::fs::read_to_string(&followups_path).unwrap_or_else(|e| {
                    panic!("[{case}] reading {}: {e}", followups_path.display())
                }),
            )
            .unwrap_or_else(|e| panic!("[{case}] parsing {}: {e}", followups_path.display()));

            for tokens_path in find_token_files(&path) {
                let alias = token_file_alias(&tokens_path);
                let model = resolve_model_alias(&alias);
                let state = states
                    .entry(model)
                    .or_insert_with(|| load_model(model, "http://localhost:30000".into()));

                let fixture: TokensFixture = serde_json::from_str(
                    &std::fs::read_to_string(&tokens_path)
                        .unwrap_or_else(|e| panic!("[{case}/{alias}] reading tokens: {e}")),
                )
                .unwrap_or_else(|e| panic!("[{case}/{alias}] parsing tokens: {e}"));

                let mut prefix = fixture.input_tokens;
                prefix.extend_from_slice(&fixture.output_tokens);

                for followup in &followups {
                    let mut followup_request_value = request_value.clone();
                    let messages = followup_request_value
                        .get_mut("messages")
                        .and_then(serde_json::Value::as_array_mut)
                        .unwrap_or_else(|| panic!("[{case}] request.json missing messages array"));
                    messages.push(assistant_message.clone());
                    messages.extend(followup.append_messages.iter().cloned());

                    let req: CreateChatCompletionRequest =
                        serde_json::from_value(followup_request_value).unwrap_or_else(|e| {
                            panic!(
                                "[{case}/{alias}/{}] parsing follow-up request: {e}",
                                followup.name
                            )
                        });
                    let (messages, tools) =
                        chat::serialize_request_for_template(&req).expect("serialize failed");
                    let (prompt, actual) =
                        chat::render_and_tokenize(state, &messages, tools.as_ref())
                            .expect("render failed");
                    case_count += 1;

                    if !actual.starts_with(&prefix) {
                        let div = prefix
                            .iter()
                            .zip(actual.iter())
                            .position(|(a, b)| a != b)
                            .unwrap_or_else(|| prefix.len().min(actual.len()));
                        let start = div.saturating_sub(10);
                        let exp_end = (div + 10).min(prefix.len());
                        let act_end = (div + 10).min(actual.len());
                        failures.push(format!(
                            "\n  fixture: {case} [{alias}/{}]\n    expected prefix: {} tokens\n    actual:          {} tokens\n    first divergence at index {div}\n    expected_prefix[{start}..{exp_end}]: {:?}\n    actual[{start}..{act_end}]:          {:?}\n    rendered follow-up prompt:\n    <<<<<\n{prompt}\n    >>>>>",
                            followup.name,
                            prefix.len(),
                            actual.len(),
                            &prefix[start..exp_end],
                            &actual[start..act_end],
                        ));
                    }
                }
            }
        }

        assert!(case_count > 0, "no follow-up fixture pairs found in {}", dir.display());
        assert!(
            failures.is_empty(),
            "tokenization follow-up prefix failures ({}):{}",
            failures.len(),
            failures.join("")
        );
    }

    #[derive(serde::Deserialize, serde::Serialize)]
    struct TokensFixture {
        input_tokens: Vec<u32>,
        output_tokens: Vec<u32>,
    }

    #[derive(serde::Deserialize)]
    struct FollowupFixture {
        name: String,
        append_messages: Vec<serde_json::Value>,
    }

    fn find_token_files(case_dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(case_dir).unwrap() {
            let path = entry.unwrap().path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else { continue };
            if name.starts_with("tokens.") && name.ends_with(".json") {
                out.push(path);
            }
        }
        out.sort();
        out
    }

    fn token_file_alias(path: &std::path::Path) -> String {
        let name = path.file_name().unwrap().to_str().unwrap();
        name.trim_start_matches("tokens.")
            .trim_end_matches(".json")
            .to_string()
    }

    // Regenerates tokens.<alias>.json and tokens.<alias>.txt for every fixture
    // across every alias in MODEL_ALIASES. Queries sglang's /tokenize for the
    // authoritative input token IDs, runs /generate for output tokens, and
    // decodes the combined sequence for the .txt companion.
    // Requires sglang running (make e2e-up). Marked #[ignore] so it only runs
    // on explicit opt-in.
    #[test]
    #[ignore]
    fn regenerate_tokenization_fixtures() {
        use crate::sglang::{GenerateRequest, GenerateResponse, SamplingParams};

        let backend = std::env::var("BACKEND_URL")
            .unwrap_or_else(|_| "http://localhost:30000".into());
        let client = reqwest::blocking::Client::new();
        let dir = fixtures_dir();

        for (alias, model) in MODEL_ALIASES {
            let state = load_model(model, backend.clone());

            for entry in std::fs::read_dir(&dir).expect("fixtures dir missing") {
                let path = entry.unwrap().path();
                if !path.is_dir() {
                    continue;
                }
                let case = path.file_name().unwrap().to_string_lossy().into_owned();
                let request_str = std::fs::read_to_string(path.join("request.json"))
                    .unwrap_or_else(|e| panic!("[{case}] request.json: {e}"));
                let req: CreateChatCompletionRequest =
                    serde_json::from_str(&request_str).unwrap();
                let (messages, tools) =
                    chat::serialize_request_for_template(&req).expect("serialize failed");
                let (prompt, _) =
                    chat::render_and_tokenize(&state, &messages, tools.as_ref())
                        .expect("render failed");

                let resp = client
                    .post(format!("{backend}/tokenize"))
                    .json(&serde_json::json!({"model": model, "prompt": prompt}))
                    .send()
                    .expect("sglang /tokenize request failed");
                let body: serde_json::Value = resp.json().unwrap();
                let input_tokens: Vec<u32> =
                    serde_json::from_value(body["tokens"].clone()).unwrap();

                let gen_req = GenerateRequest {
                    input_ids: input_tokens.clone(),
                    sampling_params: SamplingParams {
                        max_new_tokens: 32,
                        temperature: Some(0.0),
                        top_p: None,
                        stop: None,
                        frequency_penalty: None,
                        presence_penalty: None,
                    },
                    return_logprob: true,
                };

                let gen_resp = client
                    .post(format!("{backend}/generate"))
                    .json(&gen_req)
                    .send()
                    .unwrap_or_else(|e| panic!("[{case}/{alias}] generate request failed: {e}"));
                let gen_data: GenerateResponse = gen_resp.json()
                    .unwrap_or_else(|e| panic!("[{case}/{alias}] generate response parse: {e}"));

                let fixture = TokensFixture {
                    input_tokens: input_tokens.clone(),
                    output_tokens: gen_data.output_ids,
                };

                let json_path = path.join(format!("tokens.{alias}.json"));
                std::fs::write(
                    &json_path,
                    serde_json::to_string(&fixture).unwrap() + "\n",
                )
                .unwrap();

                let mut combined = fixture.input_tokens.clone();
                combined.extend_from_slice(&fixture.output_tokens);
                let decoded = state.tokenizer.decode(&combined, false).unwrap();
                let txt_path = path.join(format!("tokens.{alias}.txt"));
                std::fs::write(&txt_path, &decoded).unwrap();

                eprintln!(
                    "[{case}/{alias}] wrote {} input + {} output tokens to {}",
                    fixture.input_tokens.len(),
                    fixture.output_tokens.len(),
                    json_path.display()
                );
            }
        }
    }

    // Builds response.json for every fixture by calling chat::build_response
    // (the same function used by chat_completions_non_stream). Does not require
    // sglang. Marked #[ignore] so it only runs on explicit opt-in.
    #[test]
    #[ignore]
    fn regenerate_response_fixtures() {
        use std::collections::HashMap;
        let dir = fixtures_dir();
        let mut states: HashMap<&'static str, AppState> = HashMap::new();

        for entry in std::fs::read_dir(&dir).expect("fixtures dir missing") {
            let path = entry.unwrap().path();
            if !path.is_dir() {
                continue;
            }
            let case = path.file_name().unwrap().to_string_lossy().into_owned();

            let request_str = std::fs::read_to_string(path.join("request.json"))
                .unwrap_or_else(|e| panic!("[{case}] request.json: {e}"));
            let req: CreateChatCompletionRequest =
                serde_json::from_str(&request_str).unwrap();

            for tokens_path in find_token_files(&path) {
                let alias = token_file_alias(&tokens_path);
                let model = resolve_model_alias(&alias);
                let state = states
                    .entry(model)
                    .or_insert_with(|| load_model(model, "http://localhost:30000".into()));

                let fixture: TokensFixture = serde_json::from_str(
                    &std::fs::read_to_string(&tokens_path)
                        .unwrap_or_else(|e| panic!("[{case}/{alias}] reading tokens: {e}")),
                )
                .unwrap_or_else(|e| panic!("[{case}/{alias}] parsing tokens: {e}"));

                let text = state
                    .tokenizer
                    .decode(&fixture.output_tokens, true)
                    .unwrap_or_else(|e| panic!("[{case}/{alias}] decode: {e}"));

                let response = chat::build_response(
                    format!("turnstile-fixture-{case}"),
                    &req.model,
                    &text,
                    fixture.input_tokens.len() as u32,
                    fixture.output_tokens.len() as u32,
                );

                let response_path = path.join("response.json");
                std::fs::write(
                    &response_path,
                    serde_json::to_string_pretty(&response).unwrap() + "\n",
                )
                .unwrap();

                eprintln!(
                    "[{case}/{alias}] wrote response to {}",
                    response_path.display()
                );
            }
        }
    }

    // Verifies that response.json matches what chat::build_response produces
    // from the fixture's output tokens.
    #[test]
    fn response_fixtures() {
        use std::collections::HashMap;
        let dir = fixtures_dir();
        let mut states: HashMap<&'static str, AppState> = HashMap::new();
        let mut failures: Vec<String> = Vec::new();
        let mut case_count = 0;

        for entry in std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("cannot read fixtures dir {}: {e}", dir.display()))
        {
            let path = entry.unwrap().path();
            if !path.is_dir() {
                continue;
            }
            let case = path.file_name().unwrap().to_string_lossy().into_owned();

            let response_path = path.join("response.json");
            if !response_path.exists() {
                continue;
            }

            let request_str = std::fs::read_to_string(path.join("request.json"))
                .unwrap_or_else(|e| panic!("[{case}] request.json: {e}"));
            let req: CreateChatCompletionRequest =
                serde_json::from_str(&request_str).unwrap();

            for tokens_path in find_token_files(&path) {
                let alias = token_file_alias(&tokens_path);
                let model = resolve_model_alias(&alias);
                let state = states
                    .entry(model)
                    .or_insert_with(|| load_model(model, "http://localhost:30000".into()));

                let fixture: TokensFixture = serde_json::from_str(
                    &std::fs::read_to_string(&tokens_path)
                        .unwrap_or_else(|e| panic!("[{case}/{alias}] reading tokens: {e}")),
                )
                .unwrap_or_else(|e| panic!("[{case}/{alias}] parsing tokens: {e}"));

                let text = state
                    .tokenizer
                    .decode(&fixture.output_tokens, true)
                    .unwrap_or_else(|e| panic!("[{case}/{alias}] decode: {e}"));

                let actual = chat::build_response(
                    format!("turnstile-fixture-{case}"),
                    &req.model,
                    &text,
                    fixture.input_tokens.len() as u32,
                    fixture.output_tokens.len() as u32,
                );

                let expected: serde_json::Value =
                    serde_json::from_str(&std::fs::read_to_string(&response_path).unwrap())
                        .unwrap();
                let actual_val = serde_json::to_value(&actual).unwrap();

                case_count += 1;

                // Compare all fields except "created" (timestamp varies)
                let mut expected_cmp = expected.clone();
                let mut actual_cmp = actual_val.clone();
                expected_cmp.as_object_mut().unwrap().remove("created");
                actual_cmp.as_object_mut().unwrap().remove("created");

                if expected_cmp != actual_cmp {
                    failures.push(format!(
                        "\n  fixture: {case} [{alias}] (response mismatch)\n    expected: {}\n    actual:   {}",
                        serde_json::to_string_pretty(&expected_cmp).unwrap(),
                        serde_json::to_string_pretty(&actual_cmp).unwrap(),
                    ));
                }
            }
        }

        assert!(case_count > 0, "no response fixture pairs found in {}", dir.display());
        assert!(
            failures.is_empty(),
            "response fixture failures ({}):{}",
            failures.len(),
            failures.join("")
        );
    }

    #[test]
    fn render_parallel_tool_calls() {
        let state = load_model(MODEL, "http://localhost:30000".into());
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
