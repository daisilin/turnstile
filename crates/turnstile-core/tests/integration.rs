use std::collections::VecDeque;
use std::future::Future;
use std::io::BufRead;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use turnstile_core::{
    AppError, Backend, GenerateRequest, GenerateResponse, MetaInfo, RoutedExpertsMode,
    ServerConfig, ServerHandle, SglangFinishReason,
};

struct MockBackend {
    tokenizer: Arc<tokenizers::Tokenizer>,
    responses: Mutex<VecDeque<String>>,
    finish_reasons: Mutex<VecDeque<Option<SglangFinishReason>>>,
    routed_experts: Mutex<VecDeque<Option<String>>>,
    weight_versions: Mutex<VecDeque<Option<String>>>,
    requests: Mutex<Vec<Vec<u32>>>,
    max_new_tokens_requests: Mutex<Vec<u32>>,
    return_routed_experts_requests: Mutex<Vec<bool>>,
    default_response: String,
}

impl MockBackend {
    fn new(tokenizer: Arc<tokenizers::Tokenizer>, default_response: &str) -> Self {
        Self {
            tokenizer,
            responses: Mutex::new(VecDeque::new()),
            finish_reasons: Mutex::new(VecDeque::new()),
            routed_experts: Mutex::new(VecDeque::new()),
            weight_versions: Mutex::new(VecDeque::new()),
            requests: Mutex::new(Vec::new()),
            max_new_tokens_requests: Mutex::new(Vec::new()),
            return_routed_experts_requests: Mutex::new(Vec::new()),
            default_response: default_response.to_string(),
        }
    }

    fn enqueue_response(&self, text: &str) {
        self.responses.lock().unwrap().push_back(text.to_string());
    }

    fn enqueue_finish_reason(&self, finish_reason: SglangFinishReason) {
        self.finish_reasons
            .lock()
            .unwrap()
            .push_back(Some(finish_reason));
    }

    fn enqueue_routed_experts(&self, routed_experts: Option<&str>) {
        self.routed_experts
            .lock()
            .unwrap()
            .push_back(routed_experts.map(str::to_string));
    }

    fn enqueue_weight_version(&self, weight_version: Option<&str>) {
        self.weight_versions
            .lock()
            .unwrap()
            .push_back(weight_version.map(str::to_string));
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        self.tokenizer
            .encode(text, false)
            .expect("mock tokenizer encode failed")
            .get_ids()
            .to_vec()
    }

    fn requests(&self) -> Vec<Vec<u32>> {
        self.requests.lock().unwrap().clone()
    }

    fn max_new_tokens_requests(&self) -> Vec<u32> {
        self.max_new_tokens_requests.lock().unwrap().clone()
    }

    fn return_routed_experts_requests(&self) -> Vec<bool> {
        self.return_routed_experts_requests.lock().unwrap().clone()
    }
}

impl Backend for MockBackend {
    fn generate<'a>(
        &'a self,
        req: &'a GenerateRequest,
        _routing_key: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse, AppError>> + Send + 'a>> {
        Box::pin(async move {
            self.requests.lock().unwrap().push(req.input_ids.clone());
            self.max_new_tokens_requests
                .lock()
                .unwrap()
                .push(req.sampling_params.max_new_tokens);
            self.return_routed_experts_requests
                .lock()
                .unwrap()
                .push(req.return_routed_experts);

            let text = self
                .responses
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| self.default_response.clone());

            let output_ids = self.encode(text.as_str());
            let logprobs: Vec<(f64, u32, Option<serde_json::Value>)> =
                output_ids.iter().map(|&id| (-0.1, id, None)).collect();
            let finish_reason = self.finish_reasons.lock().unwrap().pop_front().flatten();
            let routed_experts = self.routed_experts.lock().unwrap().pop_front().flatten();
            let weight_version = self.weight_versions.lock().unwrap().pop_front().flatten();

            Ok(GenerateResponse {
                text: Some(text),
                output_ids,
                meta_info: MetaInfo {
                    finish_reason,
                    output_token_logprobs: logprobs,
                    routed_experts,
                    weight_version,
                },
            })
        })
    }

    fn abort_request<'a>(&'a self, _rid: &'a str) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        Box::pin(async {})
    }
}

#[derive(Default)]
struct CancellableSglangBackend {
    started: tokio::sync::Notify,
    aborted: tokio::sync::Notify,
    generated_rids: Mutex<Vec<String>>,
    aborted_rids: Mutex<Vec<String>>,
}

impl CancellableSglangBackend {
    fn generated_rids(&self) -> Vec<String> {
        self.generated_rids.lock().unwrap().clone()
    }

    fn aborted_rids(&self) -> Vec<String> {
        self.aborted_rids.lock().unwrap().clone()
    }
}

async fn start_cancellable_sglang_backend(
    backend: Arc<CancellableSglangBackend>,
) -> (tokio::task::JoinHandle<()>, String) {
    async fn generate(
        axum::extract::State(backend): axum::extract::State<Arc<CancellableSglangBackend>>,
        axum::Json(body): axum::Json<serde_json::Value>,
    ) -> axum::response::Response {
        if let Some(rid) = body.get("rid").and_then(|rid| rid.as_str()) {
            backend.generated_rids.lock().unwrap().push(rid.to_string());
        }
        backend.started.notify_one();
        std::future::pending().await
    }

    async fn abort_request(
        axum::extract::State(backend): axum::extract::State<Arc<CancellableSglangBackend>>,
        axum::Json(body): axum::Json<serde_json::Value>,
    ) -> axum::http::StatusCode {
        if let Some(rid) = body.get("rid").and_then(|rid| rid.as_str()) {
            backend.aborted_rids.lock().unwrap().push(rid.to_string());
        }
        backend.aborted.notify_one();
        axum::http::StatusCode::OK
    }

    async fn models() -> axum::Json<serde_json::Value> {
        axum::Json(serde_json::json!({
            "object": "list",
            "data": [{"id": "test-model", "max_model_len": 32768}]
        }))
    }

    let app = axum::Router::new()
        .route("/generate", axum::routing::post(generate))
        .route("/abort_request", axum::routing::post(abort_request))
        .route("/v1/models", axum::routing::get(models))
        .with_state(backend);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (server, format!("http://{addr}"))
}

const MODEL: &str = "Qwen/Qwen2.5-0.5B-Instruct";

fn create_mock_backend() -> Arc<MockBackend> {
    let tokenizer = turnstile_core::fixture_support::load_cached_tokenizer(MODEL);
    Arc::new(MockBackend::new(
        Arc::new(tokenizer),
        "Hello! How can I help you today?",
    ))
}

async fn start_server(backend: Arc<MockBackend>) -> (ServerHandle, String) {
    start_server_with_routing(backend, false).await
}

async fn start_server_with_routing(
    backend: Arc<MockBackend>,
    return_routed_experts: bool,
) -> (ServerHandle, String) {
    start_server_with_routing_mode(backend, return_routed_experts, RoutedExpertsMode::Strict).await
}

async fn start_server_with_routing_mode(
    backend: Arc<MockBackend>,
    return_routed_experts: bool,
    routed_experts_mode: RoutedExpertsMode,
) -> (ServerHandle, String) {
    let config = ServerConfig {
        backend_url: "http://unused:0".to_string(),
        model: MODEL.to_string(),
        listen_addr: "127.0.0.1:0".to_string(),
        return_routed_experts,
        routed_experts_mode,
        sglang_group_cache_namespace: false,
        multimodal_training_payload: turnstile_core::MultimodalTrainingPayloadMode::default(),
        response_parser: Default::default(),
    };
    let mut handle = ServerHandle::with_backend(config, backend);
    let addr = handle.start().await;
    let base_url = format!("http://{addr}");
    (handle, base_url)
}

async fn create_group(base_url: &str) -> String {
    create_group_with_max_trajectory_tokens(base_url, None).await
}

async fn create_group_with_max_trajectory_tokens(
    base_url: &str,
    max_trajectory_tokens: Option<u32>,
) -> String {
    let resp = reqwest::Client::new()
        .post(format!("{base_url}/v1/create_group"))
        .json(&serde_json::json!({
            "max_trajectory_tokens": max_trajectory_tokens
        }))
        .send()
        .await
        .expect("create group request failed");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid create group json");
    data["group_id"]
        .as_str()
        .expect("group_id should be a string")
        .to_string()
}

fn parse_sse_data_lines(body: &str) -> Vec<String> {
    body.as_bytes()
        .lines()
        .map(|l| l.unwrap())
        .filter_map(|line| line.strip_prefix("data: ").map(|s| s.to_string()))
        .collect()
}

fn mask_from_segment_info(seq: &serde_json::Value) -> Vec<bool> {
    assert!(seq.get("mask").is_none(), "mask should not be serialized");
    let token_count = seq["tokens"]
        .as_array()
        .expect("tokens should be array")
        .len();
    let segment_info = seq["segment_info"]
        .as_array()
        .expect("segment_info should be array");

    let mut mask = Vec::new();
    let mut previous = None;
    for segment in segment_info {
        let segment = segment
            .as_array()
            .expect("segment_info entries should be arrays");
        assert_eq!(segment.len(), 2, "segment_info entries should be pairs");
        let is_output = segment[0]
            .as_bool()
            .expect("segment_info is_output should be bool");
        let len = segment[1]
            .as_u64()
            .expect("segment_info length should be integer") as usize;
        assert!(len > 0, "segment_info length should be positive");
        assert_ne!(
            previous,
            Some(is_output),
            "adjacent segment_info runs should merge"
        );
        mask.extend(std::iter::repeat_n(is_output, len));
        previous = Some(is_output);
    }

    assert_eq!(mask.len(), token_count);
    mask
}

fn length_finish_reason(length: u32) -> SglangFinishReason {
    SglangFinishReason {
        kind: "length".to_string(),
        matched: None,
        length: Some(length),
    }
}

#[tokio::test]
async fn client_disconnect_aborts_inflight_backend_request() {
    let backend = Arc::new(CancellableSglangBackend::default());
    let (backend_server, backend_url) = start_cancellable_sglang_backend(backend.clone()).await;
    let config = ServerConfig {
        backend_url,
        model: MODEL.to_string(),
        listen_addr: "127.0.0.1:0".to_string(),
        return_routed_experts: false,
        routed_experts_mode: RoutedExpertsMode::Strict,
        sglang_group_cache_namespace: false,
        multimodal_training_payload: turnstile_core::MultimodalTrainingPayloadMode::default(),
        response_parser: Default::default(),
    };
    let mut handle = ServerHandle::new(config);
    let addr = handle.start().await;
    let base_url = format!("http://{addr}");
    let group = create_group(&base_url).await;
    let url = format!("{base_url}/group/{group}/v1/chat/completions");

    let client = reqwest::Client::new();
    let body = serde_json::json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "write a long answer"}],
        "max_tokens": 2048
    });
    let request_task = tokio::spawn(async move { client.post(url).json(&body).send().await });

    tokio::time::timeout(Duration::from_secs(10), backend.started.notified())
        .await
        .expect("backend generation did not start");
    request_task.abort();
    assert!(
        request_task.await.is_err_and(|err| err.is_cancelled()),
        "client request task should be cancelled"
    );

    tokio::time::timeout(Duration::from_secs(10), backend.aborted.notified())
        .await
        .expect("client disconnect did not abort backend request");

    let generated_rids = backend.generated_rids();
    let aborted_rids = backend.aborted_rids();
    assert_eq!(generated_rids.len(), 1);
    assert_eq!(
        aborted_rids, generated_rids,
        "Turnstile should abort the same SGLang rid it generated"
    );

    handle.stop().await;
    backend_server.abort();
}

#[tokio::test]
async fn healthy() {
    let backend = create_mock_backend();
    let (_handle, base_url) = start_server(backend.clone()).await;

    let resp = reqwest::get(format!("{base_url}/health"))
        .await
        .expect("server not reachable");
    assert_eq!(resp.status(), 200);
}

#[tokio::test]
async fn create_group_returns_generated_id_and_metadata() {
    let backend = create_mock_backend();
    let (_handle, base_url) = start_server(backend).await;

    let resp = reqwest::Client::new()
        .post(format!("{base_url}/v1/create_group"))
        .json(&serde_json::json!({
            "max_trajectory_tokens": 123
        }))
        .send()
        .await
        .expect("create group request failed");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid create group json");
    let group_id = data["group_id"]
        .as_str()
        .expect("group_id should be string");
    uuid::Uuid::parse_str(group_id).expect("group_id should be a uuid");
    assert_eq!(data["max_trajectory_tokens"], 123);

    let resp = reqwest::get(format!("{base_url}/group/{group_id}/v1/training/sequences"))
        .await
        .expect("training sequences request failed");
    assert_eq!(resp.status(), 200);
}

#[tokio::test]
async fn unknown_group_id_returns_not_found() {
    let backend = create_mock_backend();
    let (_handle, base_url) = start_server(backend).await;

    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8
    });
    let resp = reqwest::Client::new()
        .post(format!(
            "{base_url}/group/00000000-0000-4000-8000-000000000000/v1/chat/completions"
        ))
        .json(&body)
        .send()
        .await
        .expect("chat request failed");
    assert_eq!(resp.status(), 404);
    let data: serde_json::Value = resp.json().await.expect("response should be json");
    assert_eq!(data["error"]["type"], "not_found");
    assert!(
        data["error"]["message"]
            .as_str()
            .unwrap()
            .contains("unknown group id")
    );
}

#[tokio::test]
async fn max_trajectory_tokens_caps_backend_generation() {
    let backend = create_mock_backend();
    let (_handle, base_url) = start_server(backend.clone()).await;

    let budget_limited_group = create_group_with_max_trajectory_tokens(&base_url, Some(128)).await;
    let client_limited_group = create_group_with_max_trajectory_tokens(&base_url, Some(128)).await;
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 1000
    });

    let client = reqwest::Client::new();
    let resp = client
        .post(format!(
            "{base_url}/group/{budget_limited_group}/v1/chat/completions"
        ))
        .json(&body)
        .send()
        .await
        .expect("chat request failed");
    assert_eq!(resp.status(), 200);

    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 5
    });
    let resp = client
        .post(format!(
            "{base_url}/group/{client_limited_group}/v1/chat/completions"
        ))
        .json(&body)
        .send()
        .await
        .expect("chat request failed");
    assert_eq!(resp.status(), 200);

    let backend_requests = backend.requests();
    let max_new_tokens_requests = backend.max_new_tokens_requests();
    assert_eq!(backend_requests.len(), 2);
    assert_eq!(max_new_tokens_requests.len(), 2);
    assert_eq!(
        max_new_tokens_requests[0],
        128 - backend_requests[0].len() as u32,
        "first request should be capped by remaining trajectory budget"
    );
    assert_eq!(
        max_new_tokens_requests[1], 5,
        "second request should honor smaller client max_tokens"
    );
}

#[tokio::test]
async fn max_trajectory_tokens_rejects_with_sglang_context_window_error_contract() {
    let backend = create_mock_backend();
    let (_handle, base_url) = start_server(backend.clone()).await;

    let max_trajectory_tokens = 1;
    let group =
        create_group_with_max_trajectory_tokens(&base_url, Some(max_trajectory_tokens)).await;
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8
    });

    let resp = reqwest::Client::new()
        .post(format!("{base_url}/group/{group}/v1/chat/completions"))
        .json(&body)
        .send()
        .await
        .expect("chat request failed");
    assert_eq!(resp.status(), 400);
    let data: serde_json::Value = resp.json().await.expect("response should be json");
    assert_eq!(data["error"]["type"], "bad_request");
    let message = data["error"]["message"]
        .as_str()
        .expect("error message should be a string");

    // Turnstile rejects max_trajectory_tokens overflows before forwarding to
    // SGLang. OpenHands only recovers with condensation when LiteLLM classifies
    // the provider error as ContextWindowExceededError, so this local rejection
    // deliberately mirrors SGLang's input-too-long chat-completions wording:
    //
    //   The input ({input_tokens} tokens) is longer than the model's context
    //   length ({context_length} tokens).
    //
    let suffix = format!(
        " tokens) is longer than the model's context length ({max_trajectory_tokens} tokens)."
    );
    let input_token_count = message
        .strip_prefix("The input (")
        .and_then(|s| s.strip_suffix(&suffix))
        .unwrap_or_else(|| panic!("unexpected context-window error message: {message}"))
        .parse::<usize>()
        .expect("input token count should be numeric");
    assert!(
        input_token_count >= max_trajectory_tokens as usize,
        "input token count {input_token_count} should exceed max_trajectory_tokens {max_trajectory_tokens}"
    );
    assert!(
        backend.requests().is_empty(),
        "exhausted trajectory budget should not call backend"
    );
}

#[tokio::test]
async fn chat_completion() {
    let backend = create_mock_backend();
    let (_handle, base_url) = start_server(backend.clone()).await;

    let group = create_group(&base_url).await;
    let url = format!("{base_url}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say hello."}
        ],
        "max_tokens": 32
    });

    let client = reqwest::Client::new();
    let resp = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("server not reachable");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid response json");
    assert!(data["choices"][0]["message"]["content"].is_string());
    let content = data["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        content.contains("Hello"),
        "expected default mock response, got: {content}"
    );

    let id = data["id"].as_str().expect("id should be a string");
    assert!(
        id.starts_with("turnstile-"),
        "id should start with 'turnstile-', got: {id}"
    );

    let created = data["created"]
        .as_u64()
        .expect("created should be a number");
    assert!(
        created > 1_700_000_000,
        "created should be a reasonable Unix timestamp, got: {created}"
    );

    // Second request should get a different id
    let resp2 = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("server not reachable");
    let data2: serde_json::Value = resp2.json().await.expect("invalid response json");
    let id2 = data2["id"].as_str().expect("id should be a string");
    assert_ne!(id, id2, "two responses should have different ids");
}

#[tokio::test]
async fn sglang_length_finish_reason_surfaces_in_chat_completion() {
    let backend = create_mock_backend();
    backend.enqueue_response("This answer is intentionally unfinished");
    backend.enqueue_finish_reason(length_finish_reason(4));
    let (_handle, base_url) = start_server(backend).await;

    let group = create_group(&base_url).await;
    let url = format!("{base_url}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Write a long answer."}],
        "max_tokens": 4
    });

    let resp = reqwest::Client::new()
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("server not reachable");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid response json");
    assert_eq!(data["choices"][0]["finish_reason"], "length");
}

#[tokio::test]
async fn chat_completion_handles_split_multibyte_output() {
    let backend = create_mock_backend();
    backend.enqueue_response("\u{1D11E}");
    let (_handle, base_url) = start_server(backend.clone()).await;

    let group = create_group(&base_url).await;
    let url = format!("{base_url}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "user", "content": "Return the symbol."}
        ],
        "max_tokens": 8
    });

    let resp = reqwest::Client::new()
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("server not reachable");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid response json");
    assert_eq!(data["choices"][0]["message"]["content"], "\u{1D11E}");
    assert_eq!(
        data["usage"]["completion_tokens"],
        backend.encode("\u{1D11E}").len()
    );
}

#[tokio::test]
async fn routed_experts_disabled_by_default() {
    let backend = create_mock_backend();
    let (_handle, base_url) = start_server(backend.clone()).await;

    let group = create_group(&base_url).await;
    let url = format!("{base_url}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 4
    });

    let resp = reqwest::Client::new()
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("server not reachable");
    assert_eq!(resp.status(), 200);

    assert_eq!(backend.return_routed_experts_requests(), vec![false]);
}

#[tokio::test]
async fn training_sequences_include_routed_experts_when_enabled() {
    let backend = create_mock_backend();
    backend.enqueue_response("hello");
    backend.enqueue_routed_experts(Some("AQAAAAIAAAA="));
    let (_handle, base_url) = start_server_with_routing(backend.clone(), true).await;

    let group = create_group(&base_url).await;
    let completion_url = format!("{base_url}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 4
    });

    let resp = reqwest::Client::new()
        .post(&completion_url)
        .json(&body)
        .send()
        .await
        .expect("server not reachable");
    assert_eq!(resp.status(), 200);
    assert_eq!(backend.return_routed_experts_requests(), vec![true]);

    let sequences_url = format!("{base_url}/group/{group}/v1/training/sequences");
    let resp = reqwest::get(&sequences_url)
        .await
        .expect("training sequences request failed");
    assert_eq!(resp.status(), 200);
    let data: serde_json::Value = resp.json().await.expect("invalid sequences json");
    assert_eq!(data["sequences"][0]["routed_experts"], "AQAAAAIAAAA=");
}

#[tokio::test]
async fn compatible_routed_experts_merge_into_single_sequence() {
    let backend = create_mock_backend();
    backend.enqueue_response("Hello there!");
    backend.enqueue_response("You're welcome!");
    backend.enqueue_routed_experts(Some("AQAAAAIAAAA="));
    backend.enqueue_routed_experts(Some("AQAAAAIAAAADAAAA"));

    let (_handle, base_url) = start_server_with_routing(backend, true).await;

    let group = create_group(&base_url).await;
    let client = reqwest::Client::new();
    let completion_url = format!("{base_url}/group/{group}/v1/chat/completions");

    let body1 = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 8
    });
    let resp1 = client
        .post(&completion_url)
        .json(&body1)
        .send()
        .await
        .expect("turn 1 failed");
    assert_eq!(resp1.status(), 200);
    let data1: serde_json::Value = resp1.json().await.expect("invalid turn 1 json");
    let assistant_text = data1["choices"][0]["message"]["content"]
        .as_str()
        .expect("no assistant content in turn 1")
        .to_string();

    let body2 = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": assistant_text},
            {"role": "user", "content": "Thanks"}
        ],
        "max_tokens": 8
    });
    let resp2 = client
        .post(&completion_url)
        .json(&body2)
        .send()
        .await
        .expect("turn 2 failed");
    assert_eq!(resp2.status(), 200);

    let sequences_url = format!("{base_url}/group/{group}/v1/training/sequences");
    let resp = reqwest::get(&sequences_url)
        .await
        .expect("training sequences request failed");
    assert_eq!(resp.status(), 200);
    let data: serde_json::Value = resp.json().await.expect("invalid sequences json");
    let sequences = data["sequences"].as_array().unwrap();

    assert_eq!(sequences.len(), 1);
    assert_eq!(sequences[0]["routed_experts"], "AQAAAAIAAAADAAAA");
    assert!(sequences[0]["routed_experts"].as_str().is_some());
}

#[tokio::test]
async fn training_sequences_include_weight_version_offsets() {
    let backend = create_mock_backend();
    backend.enqueue_response("Hello there!");
    backend.enqueue_response("You're welcome!");
    backend.enqueue_weight_version(Some("default"));
    backend.enqueue_weight_version(Some("2"));

    let (_handle, base_url) = start_server(backend.clone()).await;

    let group = create_group(&base_url).await;
    let client = reqwest::Client::new();
    let completion_url = format!("{base_url}/group/{group}/v1/chat/completions");

    let body1 = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 8
    });
    let resp1 = client
        .post(&completion_url)
        .json(&body1)
        .send()
        .await
        .expect("turn 1 failed");
    assert_eq!(resp1.status(), 200);
    let data1: serde_json::Value = resp1.json().await.expect("invalid turn 1 json");
    let assistant_text = data1["choices"][0]["message"]["content"]
        .as_str()
        .expect("no assistant content in turn 1")
        .to_string();

    let body2 = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": assistant_text},
            {"role": "user", "content": "Thanks"}
        ],
        "max_tokens": 8
    });
    let resp2 = client
        .post(&completion_url)
        .json(&body2)
        .send()
        .await
        .expect("turn 2 failed");
    assert_eq!(resp2.status(), 200);

    let requests = backend.requests();
    let second_turn_offset = requests[0].len() + backend.encode("Hello there!").len();

    let sequences_url = format!("{base_url}/group/{group}/v1/training/sequences");
    let resp = reqwest::get(&sequences_url)
        .await
        .expect("training sequences request failed");
    assert_eq!(resp.status(), 200);
    let data: serde_json::Value = resp.json().await.expect("invalid sequences json");
    let sequences = data["sequences"].as_array().unwrap();
    assert_eq!(sequences.len(), 1);
    assert_eq!(
        sequences[0]["weight_versions"],
        serde_json::json!([[0, "default"], [second_turn_offset, "2"]])
    );
}

#[tokio::test]
async fn routed_experts_prefix_mismatch_explodes_into_new_sequence() {
    let backend = create_mock_backend();
    backend.enqueue_response("Hello there!");
    backend.enqueue_response("You're welcome!");
    backend.enqueue_routed_experts(Some("AQAAAAIAAAA="));
    backend.enqueue_routed_experts(Some("CQAAAAIAAAADAAAA"));

    let (_handle, base_url) = start_server_with_routing(backend.clone(), true).await;

    let group = create_group(&base_url).await;
    let client = reqwest::Client::new();
    let completion_url = format!("{base_url}/group/{group}/v1/chat/completions");

    let body1 = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 8
    });
    let resp1 = client
        .post(&completion_url)
        .json(&body1)
        .send()
        .await
        .expect("turn 1 failed");
    assert_eq!(resp1.status(), 200);
    let data1: serde_json::Value = resp1.json().await.expect("invalid turn 1 json");
    let assistant_text = data1["choices"][0]["message"]["content"]
        .as_str()
        .expect("no assistant content in turn 1")
        .to_string();

    let body2 = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": assistant_text},
            {"role": "user", "content": "Thanks"}
        ],
        "max_tokens": 8
    });
    let resp2 = client
        .post(&completion_url)
        .json(&body2)
        .send()
        .await
        .expect("turn 2 failed");
    assert_eq!(resp2.status(), 200);

    let backend_requests = backend.requests();
    assert_eq!(backend_requests.len(), 2);

    let sequences_url = format!("{base_url}/group/{group}/v1/training/sequences");
    let resp = reqwest::get(&sequences_url)
        .await
        .expect("training sequences request failed");
    assert_eq!(resp.status(), 200);
    let data: serde_json::Value = resp.json().await.expect("invalid sequences json");
    let sequences = data["sequences"].as_array().unwrap();

    assert_eq!(sequences.len(), 2);
    assert_eq!(sequences[0]["routed_experts"], "AQAAAAIAAAA=");
    assert_eq!(sequences[1]["routed_experts"], "CQAAAAIAAAADAAAA");
    assert!(sequences[1]["routed_experts"].as_str().is_some());

    let second_tokens: Vec<u32> = serde_json::from_value(sequences[1]["tokens"].clone()).unwrap();
    assert!(
        second_tokens.starts_with(&backend_requests[1]),
        "exploded sequence should start with the full second backend prompt"
    );
    assert_eq!(
        second_tokens.len(),
        backend_requests[1].len() + backend.encode("You're welcome!").len()
    );
}

#[tokio::test]
async fn latest_routed_experts_mode_merges_prefix_mismatch_into_single_sequence() {
    let backend = create_mock_backend();
    backend.enqueue_response("Hello there!");
    backend.enqueue_response("You're welcome!");
    backend.enqueue_routed_experts(Some("AQAAAAIAAAA="));
    backend.enqueue_routed_experts(Some("CQAAAAIAAAADAAAA"));

    let (_handle, base_url) =
        start_server_with_routing_mode(backend, true, RoutedExpertsMode::Latest).await;

    let group = create_group(&base_url).await;
    let client = reqwest::Client::new();
    let completion_url = format!("{base_url}/group/{group}/v1/chat/completions");

    let body1 = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 8
    });
    let resp1 = client
        .post(&completion_url)
        .json(&body1)
        .send()
        .await
        .expect("turn 1 failed");
    assert_eq!(resp1.status(), 200);
    let data1: serde_json::Value = resp1.json().await.expect("invalid turn 1 json");
    let assistant_text = data1["choices"][0]["message"]["content"]
        .as_str()
        .expect("no assistant content in turn 1")
        .to_string();

    let body2 = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": assistant_text},
            {"role": "user", "content": "Thanks"}
        ],
        "max_tokens": 8
    });
    let resp2 = client
        .post(&completion_url)
        .json(&body2)
        .send()
        .await
        .expect("turn 2 failed");
    assert_eq!(resp2.status(), 200);

    let sequences_url = format!("{base_url}/group/{group}/v1/training/sequences");
    let resp = reqwest::get(&sequences_url)
        .await
        .expect("training sequences request failed");
    assert_eq!(resp.status(), 200);
    let data: serde_json::Value = resp.json().await.expect("invalid sequences json");
    let sequences = data["sequences"].as_array().unwrap();

    assert_eq!(sequences.len(), 1);
    assert_eq!(sequences[0]["routed_experts"], "CQAAAAIAAAADAAAA");
    assert!(sequences[0]["routed_experts"].as_str().is_some());
}

#[tokio::test]
async fn streaming_chat_completion() {
    let backend = create_mock_backend();
    let (_handle, base_url) = start_server(backend).await;

    let group = create_group(&base_url).await;
    let url = format!("{base_url}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say hello."}
        ],
        "max_tokens": 32,
        "stream": true
    });

    let client = reqwest::Client::new();
    let resp = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("server not reachable");
    assert_eq!(resp.status(), 200);

    let content_type = resp
        .headers()
        .get("content-type")
        .expect("missing content-type")
        .to_str()
        .unwrap()
        .to_string();
    assert!(
        content_type.contains("text/event-stream"),
        "content-type should be text/event-stream, got: {content_type}"
    );

    let body_text = resp.text().await.expect("failed to read response body");
    let data_lines = parse_sse_data_lines(&body_text);

    assert!(
        data_lines.len() >= 3,
        "should have at least 3 SSE data lines (role + content + finish), got {}",
        data_lines.len()
    );

    assert_eq!(
        data_lines.last().unwrap(),
        "[DONE]",
        "stream should end with [DONE]"
    );

    let chunks: Vec<serde_json::Value> = data_lines
        .iter()
        .filter(|l| *l != "[DONE]")
        .map(|l| serde_json::from_str(l).expect("SSE data should be valid JSON"))
        .collect();

    let id = chunks[0]["id"].as_str().expect("chunk should have id");
    assert!(id.starts_with("turnstile-"));
    for chunk in &chunks {
        assert_eq!(chunk["id"].as_str().unwrap(), id);
        assert_eq!(chunk["object"].as_str().unwrap(), "chat.completion.chunk");
    }

    // First chunk announces assistant role
    let first_delta = &chunks[0]["choices"][0]["delta"];
    assert_eq!(first_delta["role"].as_str().unwrap(), "assistant");

    // At least one chunk has content
    let content_chunks: Vec<&serde_json::Value> = chunks[1..chunks.len() - 1]
        .iter()
        .filter(|c| c["choices"][0]["delta"]["content"].is_string())
        .collect();
    assert!(!content_chunks.is_empty());

    // Full text is non-empty
    let full_text: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert!(!full_text.is_empty());

    // Last chunk has finish_reason
    let last_chunk = chunks.last().unwrap();
    assert_eq!(
        last_chunk["choices"][0]["finish_reason"].as_str().unwrap(),
        "stop"
    );
}

#[tokio::test]
async fn sglang_length_finish_reason_surfaces_in_streaming_chat_completion() {
    let backend = create_mock_backend();
    backend.enqueue_response("This streamed answer is intentionally unfinished");
    backend.enqueue_finish_reason(length_finish_reason(4));
    let (_handle, base_url) = start_server(backend).await;

    let group = create_group(&base_url).await;
    let url = format!("{base_url}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Write a long answer."}],
        "max_tokens": 4,
        "stream": true
    });

    let resp = reqwest::Client::new()
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("server not reachable");
    assert_eq!(resp.status(), 200);

    let body_text = resp.text().await.expect("failed to read response body");
    let data_lines = parse_sse_data_lines(&body_text);
    let chunks: Vec<serde_json::Value> = data_lines
        .iter()
        .filter(|l| *l != "[DONE]")
        .map(|l| serde_json::from_str(l).expect("SSE data should be valid JSON"))
        .collect();

    let last_chunk = chunks.last().expect("stream should include finish chunk");
    assert_eq!(last_chunk["choices"][0]["finish_reason"], "length");
}

#[tokio::test]
async fn training_sequences_filtered_by_group() {
    let backend = create_mock_backend();
    let (_handle, base_url) = start_server(backend).await;

    let group = create_group(&base_url).await;
    let completion_url = format!("{base_url}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8
    });

    let client = reqwest::Client::new();
    let resp = client
        .post(&completion_url)
        .json(&body)
        .send()
        .await
        .expect("server not reachable");
    assert_eq!(resp.status(), 200);

    let sequences_url = format!("{base_url}/group/{group}/v1/training/sequences");
    let resp = reqwest::get(&sequences_url)
        .await
        .expect("server not reachable");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid response json");
    let sequences = data["sequences"]
        .as_array()
        .expect("sequences should be an array");
    assert!(!sequences.is_empty(), "should have at least one sequence");

    let seq = &sequences[0];
    let tokens = seq["tokens"].as_array().expect("tokens should be array");
    let logprobs = seq["logprobs"]
        .as_array()
        .expect("logprobs should be array");
    let mask = mask_from_segment_info(seq);

    assert!(!tokens.is_empty());
    assert_eq!(mask.len(), tokens.len());
    assert_eq!(logprobs.len(), tokens.len());

    let input_count = mask.iter().filter(|&&m| !m).count();
    let output_count = mask.iter().filter(|&&m| m).count();
    assert!(input_count > 0, "should have input tokens");
    assert!(output_count > 0, "should have output tokens");

    // mask should be contiguous: all false then all true
    let first_true = mask.iter().position(|&m| m).unwrap();
    for (i, m) in mask.iter().enumerate() {
        if i < first_true {
            assert!(!m, "mask[{i}] should be false");
        } else {
            assert!(*m, "mask[{i}] should be true");
        }
    }

    // input positions have 0.0 logprobs, output positions <= 0.0
    for (i, lp) in logprobs.iter().enumerate() {
        let val = lp.as_f64().expect("logprob should be a float");
        if i < first_true {
            assert_eq!(val, 0.0, "input logprob[{i}] should be 0.0");
        } else {
            assert!(val <= 0.0, "output logprob[{i}] should be <= 0, got {val}");
        }
    }

    // Other group should be empty
    let other_group = create_group(&base_url).await;
    let other_url = format!("{base_url}/group/{other_group}/v1/training/sequences");
    let resp = reqwest::get(&other_url)
        .await
        .expect("server not reachable");
    let data: serde_json::Value = resp.json().await.unwrap();
    let other = data["sequences"].as_array().unwrap();
    assert!(other.is_empty(), "unused group should have no sequences");
}

#[tokio::test]
async fn multi_turn_merges_into_single_sequence() {
    let backend = create_mock_backend();
    backend.enqueue_response("Hello there!");
    backend.enqueue_response("You're welcome!");

    let (_handle, base_url) = start_server(backend.clone()).await;

    let group = create_group(&base_url).await;
    let client = reqwest::Client::new();
    let completion_url = format!("{base_url}/group/{group}/v1/chat/completions");

    // Turn 1
    let body1 = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"}
        ],
        "max_tokens": 8
    });
    let resp1 = client
        .post(&completion_url)
        .json(&body1)
        .send()
        .await
        .expect("turn 1 failed");
    assert_eq!(resp1.status(), 200);
    let data1: serde_json::Value = resp1.json().await.expect("invalid turn 1 json");
    let assistant_text = data1["choices"][0]["message"]["content"]
        .as_str()
        .expect("no assistant content in turn 1")
        .to_string();

    // Turn 2: extends the conversation
    let body2 = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": assistant_text},
            {"role": "user", "content": "Thanks"}
        ],
        "max_tokens": 8
    });
    let resp2 = client
        .post(&completion_url)
        .json(&body2)
        .send()
        .await
        .expect("turn 2 failed");
    assert_eq!(resp2.status(), 200);

    let backend_requests = backend.requests();
    assert_eq!(backend_requests.len(), 2);
    let turn1_output_tokens = backend.encode("Hello there!");
    assert!(
        backend_requests[1].starts_with(&backend_requests[0]),
        "second backend request should include the first prompt prefix"
    );
    let output_start = backend_requests[0].len();
    let output_end = output_start + turn1_output_tokens.len();
    assert_eq!(
        &backend_requests[1][output_start..output_end],
        turn1_output_tokens.as_slice(),
        "second backend request should stitch stored first-turn output ids verbatim"
    );

    // Should merge into exactly 1 sequence
    let sequences_url = format!("{base_url}/group/{group}/v1/training/sequences");
    let resp = reqwest::get(&sequences_url)
        .await
        .expect("training sequences request failed");
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.expect("invalid sequences json");
    let sequences = data["sequences"]
        .as_array()
        .expect("sequences should be an array");
    assert_eq!(
        sequences.len(),
        1,
        "two continuation turns should merge into one sequence, got {}",
        sequences.len()
    );

    let seq = &sequences[0];
    let mask = mask_from_segment_info(seq);
    let tokens = seq["tokens"].as_array().expect("tokens should be array");
    let logprobs = seq["logprobs"]
        .as_array()
        .expect("logprobs should be array");

    assert_eq!(mask.len(), tokens.len());
    assert_eq!(logprobs.len(), tokens.len());

    // Mask should have two output regions separated by a false region
    let first_true = mask.iter().position(|&m| m).unwrap();
    let false_after_first_output = mask[first_true..].iter().position(|&m| !m);
    assert!(
        false_after_first_output.is_some(),
        "mask should have a false region between two output regions"
    );
    let gap_start = first_true + false_after_first_output.unwrap();
    let second_true = mask[gap_start..].iter().position(|&m| m);
    assert!(
        second_true.is_some(),
        "mask should have a second output region after the gap"
    );
}

#[tokio::test]
async fn interleaved_conversations_produce_separate_sequences() {
    let backend = create_mock_backend();
    backend.enqueue_response("Paris is the capital.");
    backend.enqueue_response("56.");
    backend.enqueue_response("Berlin is the capital.");
    backend.enqueue_response("54.");

    let (_handle, base_url) = start_server(backend).await;

    let group = create_group(&base_url).await;
    let client = reqwest::Client::new();
    let completion_url = format!("{base_url}/group/{group}/v1/chat/completions");

    // A1
    let a1_body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France?"}
        ],
        "max_tokens": 8
    });
    let a1_resp = client
        .post(&completion_url)
        .json(&a1_body)
        .send()
        .await
        .unwrap();
    assert_eq!(a1_resp.status(), 200);
    let a1_data: serde_json::Value = a1_resp.json().await.unwrap();
    let a1_assistant = a1_data["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();

    // B1
    let b1_body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a math tutor."},
            {"role": "user", "content": "What is 7 times 8?"}
        ],
        "max_tokens": 8
    });
    let b1_resp = client
        .post(&completion_url)
        .json(&b1_body)
        .send()
        .await
        .unwrap();
    assert_eq!(b1_resp.status(), 200);
    let b1_data: serde_json::Value = b1_resp.json().await.unwrap();
    let b1_assistant = b1_data["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();

    // A2
    let a2_body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": a1_assistant},
            {"role": "user", "content": "And what about Germany?"}
        ],
        "max_tokens": 8
    });
    let a2_resp = client
        .post(&completion_url)
        .json(&a2_body)
        .send()
        .await
        .unwrap();
    assert_eq!(a2_resp.status(), 200);

    // B2
    let b2_body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a math tutor."},
            {"role": "user", "content": "What is 7 times 8?"},
            {"role": "assistant", "content": b1_assistant},
            {"role": "user", "content": "And 9 times 6?"}
        ],
        "max_tokens": 8
    });
    let b2_resp = client
        .post(&completion_url)
        .json(&b2_body)
        .send()
        .await
        .unwrap();
    assert_eq!(b2_resp.status(), 200);

    // Should produce exactly 2 sequences
    let sequences_url = format!("{base_url}/group/{group}/v1/training/sequences");
    let resp = reqwest::get(&sequences_url).await.unwrap();
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.unwrap();
    let sequences = data["sequences"].as_array().unwrap();
    assert_eq!(
        sequences.len(),
        2,
        "two interleaved conversations should produce 2 sequences, got {}",
        sequences.len()
    );

    // Each should have two output regions
    for (i, seq) in sequences.iter().enumerate() {
        let mask = mask_from_segment_info(seq);
        let tokens = seq["tokens"].as_array().unwrap();
        let logprobs = seq["logprobs"].as_array().unwrap();

        assert_eq!(mask.len(), tokens.len());
        assert_eq!(logprobs.len(), tokens.len());

        let first_true = mask
            .iter()
            .position(|&m| m)
            .unwrap_or_else(|| panic!("sequence {i} should have output tokens"));
        let false_after = mask[first_true..].iter().position(|&m| !m);
        assert!(
            false_after.is_some(),
            "sequence {i} should have a gap between output regions"
        );
        let gap_start = first_true + false_after.unwrap();
        let second_true = mask[gap_start..].iter().position(|&m| m);
        assert!(
            second_true.is_some(),
            "sequence {i} should have a second output region"
        );
    }
}

#[tokio::test]
async fn delete_training_sequences() {
    let backend = create_mock_backend();
    let (_handle, base_url) = start_server(backend).await;

    let client = reqwest::Client::new();
    let chat_body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8
    });

    // Create training data in two groups
    let group = create_group(&base_url).await;
    let other_group = create_group(&base_url).await;
    let resp = client
        .post(format!("{base_url}/group/{group}/v1/chat/completions"))
        .json(&chat_body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let resp = client
        .post(format!(
            "{base_url}/group/{other_group}/v1/chat/completions"
        ))
        .json(&chat_body)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    // Verify both have sequences
    let data: serde_json::Value =
        reqwest::get(format!("{base_url}/group/{group}/v1/training/sequences"))
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    assert!(!data["sequences"].as_array().unwrap().is_empty());

    let data: serde_json::Value = reqwest::get(format!(
        "{base_url}/group/{other_group}/v1/training/sequences"
    ))
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    assert!(!data["sequences"].as_array().unwrap().is_empty());

    // DELETE the first group
    let resp = client
        .delete(format!("{base_url}/group/{group}/v1/training/sequences"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 204);

    // First group now empty
    let data: serde_json::Value =
        reqwest::get(format!("{base_url}/group/{group}/v1/training/sequences"))
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    assert!(data["sequences"].as_array().unwrap().is_empty());

    // Other group unaffected
    let data: serde_json::Value = reqwest::get(format!(
        "{base_url}/group/{other_group}/v1/training/sequences"
    ))
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    assert!(!data["sequences"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn invalid_group_id() {
    let backend = create_mock_backend();
    let (_handle, base_url) = start_server(backend).await;

    let url = format!("{base_url}/group/has%20spaces/v1/chat/completions");
    let body = serde_json::json!({
        "model": "test",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8
    });
    let resp = reqwest::Client::new()
        .post(&url)
        .json(&body)
        .send()
        .await
        .expect("server not reachable");
    assert_eq!(resp.status(), 400);
    let data: serde_json::Value = resp.json().await.expect("response should be json");
    assert_eq!(data["error"]["type"], "bad_request");
    assert!(
        data["error"]["message"]
            .as_str()
            .unwrap()
            .contains("invalid group id")
    );
}

#[tokio::test]
async fn streaming_records_training_data() {
    let backend = create_mock_backend();
    let (_handle, base_url) = start_server(backend).await;

    let group = create_group(&base_url).await;
    let client = reqwest::Client::new();

    let completion_url = format!("{base_url}/group/{group}/v1/chat/completions");
    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 8,
        "stream": true
    });
    let resp = client
        .post(&completion_url)
        .json(&body)
        .send()
        .await
        .expect("server not reachable");
    assert_eq!(resp.status(), 200);
    let _ = resp.text().await.expect("failed to read stream body");

    // Training sequences should be recorded
    let sequences_url = format!("{base_url}/group/{group}/v1/training/sequences");
    let resp = reqwest::get(&sequences_url).await.unwrap();
    assert_eq!(resp.status(), 200);

    let data: serde_json::Value = resp.json().await.unwrap();
    let sequences = data["sequences"].as_array().unwrap();
    assert!(
        !sequences.is_empty(),
        "streaming request should produce training sequences"
    );

    let seq = &sequences[0];
    let tokens = seq["tokens"].as_array().unwrap();
    let mask = mask_from_segment_info(seq);
    let logprobs = seq["logprobs"].as_array().unwrap();

    assert!(!tokens.is_empty());
    assert_eq!(mask.len(), tokens.len());
    assert_eq!(logprobs.len(), tokens.len());

    let output_count = mask.iter().filter(|&&m| m).count();
    assert!(output_count > 0, "should have output tokens");
}

#[tokio::test]
async fn tool_call_messages_accepted() {
    let backend = create_mock_backend();
    backend.enqueue_response("The weather in San Francisco is 72°F and sunny.");

    let (_handle, base_url) = start_server(backend).await;

    let group = create_group(&base_url).await;
    let client = reqwest::Client::new();
    let completion_url = format!("{base_url}/group/{group}/v1/chat/completions");

    let body = serde_json::json!({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "user", "content": "What's the weather in San Francisco?"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "type": "function",
                    "id": "call_weather_1",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"location\":\"San Francisco\"}"
                    }
                }]
            },
            {
                "role": "tool",
                "tool_call_id": "call_weather_1",
                "content": "{\"temperature\": 72, \"condition\": \"sunny\"}"
            }
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City name"}
                    },
                    "required": ["location"]
                }
            }
        }],
        "max_tokens": 32
    });

    let resp = client
        .post(&completion_url)
        .json(&body)
        .send()
        .await
        .expect("server not reachable");
    assert_eq!(resp.status(), 200, "tool call conversation should succeed");

    let data: serde_json::Value = resp.json().await.unwrap();
    assert!(data["choices"][0]["message"]["content"].is_string());

    // Verify training sequences are recorded
    let sequences_url = format!("{base_url}/group/{group}/v1/training/sequences");
    let resp = reqwest::get(&sequences_url).await.unwrap();
    assert_eq!(resp.status(), 200);

    let seq_data: serde_json::Value = resp.json().await.unwrap();
    let sequences = seq_data["sequences"].as_array().unwrap();
    assert!(!sequences.is_empty());
}
