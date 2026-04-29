use std::env;

use async_openai::types::chat::{
    ChatChoice, ChatCompletionResponseMessage, CompletionUsage, CreateChatCompletionRequest,
    CreateChatCompletionResponse, FinishReason, Role,
};
use axum::{Json, Router, http::StatusCode, routing::get, routing::post};
use serde::{Deserialize, Serialize};

fn backend_url() -> String {
    env::var("BACKEND_URL").unwrap_or_else(|_| "http://localhost:30000".to_string())
}

fn listen_addr() -> String {
    env::var("TURNSTILE_LISTEN_ADDR").unwrap_or_else(|_| "0.0.0.0:8080".to_string())
}

pub fn router() -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/training/episodes", get(training_episodes))
}

pub async fn serve() {
    let addr = listen_addr();
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    eprintln!("turnstile listening on {addr}");
    axum::serve(listener, router()).await.unwrap();
}

async fn health() -> StatusCode {
    StatusCode::OK
}

#[derive(Serialize)]
struct TrainingEpisodesResponse {
    episodes: Vec<serde_json::Value>,
}

async fn training_episodes() -> Json<TrainingEpisodesResponse> {
    Json(TrainingEpisodesResponse { episodes: vec![] })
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
#[allow(dead_code)]
struct GenerateResponse {
    output_ids: Vec<u32>,
}

// async-openai response structs include fields OpenAI has deprecated (function_call,
// system_fingerprint). They don't impl Default, so we must set them explicitly.
#[allow(deprecated)]
async fn chat_completions(
    Json(req): Json<CreateChatCompletionRequest>,
) -> Result<Json<CreateChatCompletionResponse>, StatusCode> {
    let client = reqwest::Client::new();
    let backend = backend_url();

    let gen_req = GenerateRequest {
        input_ids: vec![1, 2, 3],
        sampling_params: SamplingParams {
            max_new_tokens: req.max_completion_tokens.unwrap_or(32),
        },
    };

    let gen_resp = client
        .post(format!("{backend}/generate"))
        .json(&gen_req)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;

    let _gen_data: GenerateResponse = gen_resp.json().await.map_err(|_| StatusCode::BAD_GATEWAY)?;

    let response = CreateChatCompletionResponse {
        id: "turnstile-0".to_string(),
        object: "chat.completion".to_string(),
        created: 0,
        model: req.model.clone(),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatCompletionResponseMessage {
                role: Role::Assistant,
                content: Some("Hello! How can I help you today?".to_string()),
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
            prompt_tokens: 3,
            completion_tokens: 8,
            total_tokens: 11,
            ..Default::default()
        }),
        service_tier: None,
        system_fingerprint: None,
    };

    Ok(Json(response))
}
