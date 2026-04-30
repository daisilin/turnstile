use std::env;
use std::sync::{Arc, Mutex};

use async_openai::types::chat::{
    ChatChoice, ChatCompletionResponseMessage, CompletionUsage, CreateChatCompletionRequest,
    CreateChatCompletionResponse, FinishReason, Role,
};
use axum::extract::Path;
use axum::http::Request;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json, Router, extract::State, http::StatusCode, middleware, routing::get, routing::post};
use serde::{Deserialize, Serialize};

fn backend_url() -> String {
    env::var("BACKEND_URL").unwrap_or_else(|_| "http://localhost:30000".to_string())
}

fn listen_addr() -> String {
    env::var("TURNSTILE_LISTEN_ADDR").unwrap_or_else(|_| "0.0.0.0:8080".to_string())
}

fn model_name() -> String {
    env::var("MODEL_NAME").expect("MODEL_NAME must be set")
}

#[derive(Clone, Debug)]
struct GroupId(String);

#[derive(Clone, Debug, Serialize)]
struct RequestRecord {
    group_id: String,
    model: String,
    prompt_tokens: u32,
    completion_tokens: u32,
    timestamp: u64,
}

#[derive(Clone)]
struct AppState {
    tokenizer: Arc<tokenizers::Tokenizer>,
    chat_template: Arc<minijinja::Environment<'static>>,
    request_log: Arc<Mutex<Vec<RequestRecord>>>,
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

fn load_hf_model(model: &str) -> AppState {
    eprintln!("loading tokenizer for {model}...");

    let tokenizer = tokenizers::Tokenizer::from_pretrained(model, None)
        .expect("failed to load tokenizer");

    let template_str = load_hf_chat_template(model);

    let mut env = minijinja::Environment::new();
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

    AppState {
        tokenizer: Arc::new(tokenizer),
        chat_template: Arc::new(env),
        request_log: Arc::new(Mutex::new(Vec::new())),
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
        return StatusCode::BAD_REQUEST.into_response();
    }
    request.extensions_mut().insert(GroupId(group_id));
    next.run(request).await
}

fn api_routes() -> Router<AppState> {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/training/episodes", get(training_episodes))
}

fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .nest(
            "/group/{group_id}",
            api_routes().layer(middleware::from_fn(extract_group_id)),
        )
        .with_state(state)
}

pub async fn serve() {
    let model = model_name();
    let state = load_hf_model(&model);
    let addr = listen_addr();
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    eprintln!("turnstile listening on {addr}");
    axum::serve(listener, router(state)).await.unwrap();
}

async fn health() -> StatusCode {
    StatusCode::OK
}

#[derive(Serialize)]
struct TrainingEpisodesResponse {
    episodes: Vec<serde_json::Value>,
}

async fn training_episodes(
    State(state): State<AppState>,
    Extension(group_id): Extension<GroupId>,
) -> Json<TrainingEpisodesResponse> {
    let log = state
        .request_log
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let episodes = log
        .iter()
        .filter(|r| r.group_id == group_id.0)
        .cloned()
        .map(|r| serde_json::to_value(r).unwrap())
        .collect();
    Json(TrainingEpisodesResponse { episodes })
}

#[derive(Serialize)]
struct GenerateRequest {
    input_ids: Vec<u32>,
    sampling_params: SamplingParams,
}

#[derive(Serialize)]
struct SamplingParams {
    max_new_tokens: u32,
}

#[derive(Deserialize)]
struct GenerateResponse {
    output_ids: Vec<u32>,
}

// async-openai response structs include fields OpenAI has deprecated (function_call,
// system_fingerprint). They don't impl Default, so we must set them explicitly.
#[allow(deprecated)]
async fn chat_completions(
    State(state): State<AppState>,
    Extension(group_id): Extension<GroupId>,
    Json(req): Json<CreateChatCompletionRequest>,
) -> Result<Json<CreateChatCompletionResponse>, StatusCode> {
    // ChatCompletionRequestMessage derives Serialize with #[serde(tag = "role")],
    // so serializing produces the {role, content} JSON the chat template expects.
    let messages_json = serde_json::to_value(&req.messages).map_err(|e| {
        eprintln!("message serialization error: {e}");
        StatusCode::BAD_REQUEST
    })?;

    let tmpl = state.chat_template.get_template("chat").map_err(|e| {
        eprintln!("template error: {e}");
        StatusCode::INTERNAL_SERVER_ERROR
    })?;
    let prompt = tmpl
        .render(minijinja::context! {
            messages => messages_json,
            add_generation_prompt => true,
        })
        .map_err(|e| {
            eprintln!("template render error: {e}");
            StatusCode::BAD_REQUEST
        })?;

    let encoding = state
        .tokenizer
        .encode(prompt.as_str(), false)
        .map_err(|e| {
            eprintln!("tokenize error: {e}");
            StatusCode::INTERNAL_SERVER_ERROR
        })?;
    let input_ids = encoding.get_ids().to_vec();
    let input_len = input_ids.len();

    let max_new_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(32);

    let gen_req = GenerateRequest {
        input_ids,
        sampling_params: SamplingParams { max_new_tokens },
    };

    let client = reqwest::Client::new();
    let backend = backend_url();

    let gen_resp = client
        .post(format!("{backend}/generate"))
        .json(&gen_req)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;

    let gen_data: GenerateResponse = gen_resp.json().await.map_err(|_| StatusCode::BAD_GATEWAY)?;

    let text = state.tokenizer.decode(&gen_data.output_ids, true).map_err(|e| {
        eprintln!("decode error: {e}");
        StatusCode::INTERNAL_SERVER_ERROR
    })?;

    let prompt_tokens = input_len as u32;
    let completion_tokens = gen_data.output_ids.len() as u32;

    let response = CreateChatCompletionResponse {
        id: "turnstile-0".to_string(),
        object: "chat.completion".to_string(),
        created: 0,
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
            prompt_tokens,
            completion_tokens,
            timestamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        });

    Ok(Json(response))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: &str = "Qwen/Qwen2.5-0.5B-Instruct";

    #[test]
    fn load_tokenizer_and_template() {
        let state = load_hf_model(MODEL);
        state
            .chat_template
            .get_template("chat")
            .expect("chat template should be loaded");
    }

    #[test]
    fn render_chat_template() {
        let state = load_hf_model(MODEL);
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
        let state = load_hf_model(MODEL);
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
}
