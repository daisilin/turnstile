use std::future::Future;
use std::pin::Pin;

use crate::error::AppError;
use crate::sglang::{GenerateRequest, GenerateResponse, ModelsResponse, WorkersResponse};

tokio::task_local! {
    static BACKEND_REQUEST_RID: String;
}

pub trait Backend: Send + Sync {
    fn generate<'a>(
        &'a self,
        req: &'a GenerateRequest,
    ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse, AppError>> + Send + 'a>>;

    fn abort_request<'a>(&'a self, rid: &'a str) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>>;

    fn max_model_len<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = Result<u32, AppError>> + Send + 'a>> {
        Box::pin(async { Ok(u32::MAX) })
    }
}

pub struct SglangBackend {
    pub(crate) client: reqwest::Client,
    pub(crate) url: String,
}

pub async fn query_max_model_len(
    client: &reqwest::Client,
    backend_url: &str,
) -> Result<u32, AppError> {
    let models = query_models(client, backend_url).await?;
    if let Some(max_model_len) = max_model_len_from_models(&models) {
        return Ok(max_model_len);
    }

    let worker_url = query_first_worker_url(client, backend_url).await?;
    let worker_models = query_models(client, &worker_url).await.map_err(|e| {
        AppError::BackendUnavailable(format!(
            "failed to query first worker max_model_len at {worker_url}: {e}"
        ))
    })?;
    max_model_len_from_models(&worker_models).ok_or_else(|| {
        AppError::BackendUnavailable(format!(
            "first worker /v1/models at {worker_url} returned no max_model_len"
        ))
    })
}

async fn query_models(
    client: &reqwest::Client,
    backend_url: &str,
) -> Result<ModelsResponse, AppError> {
    let url = format!("{backend_url}/v1/models");
    let resp =
        client.get(&url).send().await.map_err(|e| {
            AppError::BackendUnavailable(format!("failed to query /v1/models: {e}"))
        })?;

    if !resp.status().is_success() {
        return Err(AppError::BackendUnavailable(format!(
            "/v1/models returned {}",
            resp.status()
        )));
    }

    let models: ModelsResponse = resp.json().await.map_err(|e| {
        AppError::BackendUnavailable(format!("failed to parse /v1/models response: {e}"))
    })?;

    Ok(models)
}

fn max_model_len_from_models(models: &ModelsResponse) -> Option<u32> {
    models.data.first().and_then(|m| m.max_model_len)
}

async fn query_first_worker_url(
    client: &reqwest::Client,
    backend_url: &str,
) -> Result<String, AppError> {
    let url = format!("{backend_url}/workers");
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| AppError::BackendUnavailable(format!("failed to query /workers: {e}")))?;

    if !resp.status().is_success() {
        return Err(AppError::BackendUnavailable(format!(
            "/workers returned {}",
            resp.status()
        )));
    }

    let workers: WorkersResponse = resp.json().await.map_err(|e| {
        AppError::BackendUnavailable(format!("failed to parse /workers response: {e}"))
    })?;

    workers
        .workers
        .first()
        .and_then(|w| w.url.clone())
        .filter(|url| !url.is_empty())
        .ok_or_else(|| AppError::BackendUnavailable("/workers returned no worker URL".into()))
}

pub(crate) async fn with_request_rid<T>(rid: String, future: impl Future<Output = T>) -> T {
    BACKEND_REQUEST_RID.scope(rid, future).await
}

fn backend_error_body(body: &str) -> serde_json::Value {
    serde_json::from_str(body).unwrap_or_else(|_| serde_json::Value::String(body.to_string()))
}

fn generate_request_body(req: &GenerateRequest) -> Result<serde_json::Value, AppError> {
    let mut body = serde_json::to_value(req)
        .map_err(|e| AppError::Internal(format!("backend request serialization failed: {e}")))?;
    if let Ok(rid) = BACKEND_REQUEST_RID.try_with(Clone::clone) {
        let Some(object) = body.as_object_mut() else {
            return Err(AppError::Internal(
                "backend request serialization produced a non-object".to_string(),
            ));
        };
        object.insert("rid".to_string(), serde_json::Value::String(rid));
    }
    Ok(body)
}

impl Backend for SglangBackend {
    fn generate<'a>(
        &'a self,
        req: &'a GenerateRequest,
    ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse, AppError>> + Send + 'a>> {
        Box::pin(async move {
            let body = generate_request_body(req)?;
            let resp = self
                .client
                .post(format!("{}/generate", self.url))
                .json(&body)
                .send()
                .await
                .map_err(|e| {
                    AppError::BackendUnavailable(format!("backend request failed: {e}"))
                })?;

            let status = resp.status();
            if !status.is_success() {
                let body = resp.text().await.map_err(|e| {
                    AppError::BackendUnavailable(format!("backend error response read failed: {e}"))
                })?;
                let message = format!("backend returned {status}");
                let backend_error = backend_error_body(&body);
                if status == reqwest::StatusCode::BAD_REQUEST {
                    return Err(AppError::BadRequestWithBackendError {
                        message,
                        backend_error,
                    });
                }
                return Err(AppError::BackendUnavailableWithBackendError {
                    message,
                    backend_error,
                });
            }

            resp.json().await.map_err(|e| {
                AppError::BackendUnavailable(format!("backend response parse error: {e}"))
            })
        })
    }

    fn abort_request<'a>(&'a self, rid: &'a str) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        Box::pin(async move {
            let resp = self
                .client
                .post(format!("{}/abort_request", self.url))
                .json(&serde_json::json!({
                    "rid": rid,
                    "abort_all": false,
                }))
                .send()
                .await;

            match resp {
                Ok(resp) if !resp.status().is_success() => {
                    tracing::warn!(
                        status = %resp.status(),
                        rid = %rid,
                        "backend abort_request returned non-success status"
                    );
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        rid = %rid,
                        "backend abort_request failed"
                    );
                }
            }
        })
    }

    fn max_model_len<'a>(
        &'a self,
    ) -> Pin<Box<dyn Future<Output = Result<u32, AppError>> + Send + 'a>> {
        Box::pin(async move { query_max_model_len(&self.client, &self.url).await })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_error_body_preserves_json_or_string() {
        assert_eq!(backend_error_body(r#"{"error":"bad"}"#)["error"], "bad");
        assert_eq!(
            backend_error_body("plain text error"),
            serde_json::Value::String("plain text error".to_string())
        );
    }

    async fn start_app(app: axum::Router) -> (tokio::task::JoinHandle<()>, String) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (server, format!("http://{addr}"))
    }

    #[tokio::test]
    async fn query_max_model_len_parses_response() {
        let app = axum::Router::new().route(
            "/v1/models",
            axum::routing::get(|| async {
                axum::Json(serde_json::json!({
                    "object": "list",
                    "data": [{
                        "id": "Qwen/Qwen2.5-7B-Instruct",
                        "object": "model",
                        "created": 1234567890,
                        "owned_by": "sglang",
                        "root": "Qwen/Qwen2.5-7B-Instruct",
                        "max_model_len": 32768
                    }]
                }))
            }),
        );
        let (server, backend_url) = start_app(app).await;

        let client = reqwest::Client::new();
        let result = query_max_model_len(&client, &backend_url).await;
        server.abort();

        assert_eq!(result.unwrap(), 32768);
    }

    #[tokio::test]
    async fn query_max_model_len_falls_back_to_first_router_worker() {
        let worker_app = axum::Router::new().route(
            "/v1/models",
            axum::routing::get(|| async {
                axum::Json(serde_json::json!({
                    "object": "list",
                    "data": [{
                        "id": "Qwen/Qwen2.5-7B-Instruct",
                        "max_model_len": 32768
                    }]
                }))
            }),
        );
        let (worker_server, worker_url) = start_app(worker_app).await;

        let router_app = axum::Router::new()
            .route(
                "/v1/models",
                axum::routing::get(|| async {
                    axum::Json(serde_json::json!({
                        "object": "list",
                        "data": [{
                            "id": "Qwen/Qwen2.5-7B-Instruct",
                            "object": "model"
                        }]
                    }))
                }),
            )
            .route(
                "/workers",
                axum::routing::get(move || {
                    let worker_url = worker_url.clone();
                    async move {
                        axum::Json(serde_json::json!({
                            "workers": [{
                                "id": "worker-1",
                                "url": worker_url,
                                "is_healthy": true
                            }],
                            "total": 1
                        }))
                    }
                }),
            );
        let (router_server, router_url) = start_app(router_app).await;

        let client = reqwest::Client::new();
        let result = query_max_model_len(&client, &router_url).await;
        router_server.abort();
        worker_server.abort();

        assert_eq!(result.unwrap(), 32768);
    }

    #[tokio::test]
    async fn query_max_model_len_errors_on_empty_data() {
        let app = axum::Router::new().route(
            "/v1/models",
            axum::routing::get(|| async {
                axum::Json(serde_json::json!({
                    "object": "list",
                    "data": []
                }))
            }),
        );
        let (server, backend_url) = start_app(app).await;

        let client = reqwest::Client::new();
        let result = query_max_model_len(&client, &backend_url).await;
        server.abort();

        assert!(matches!(result, Err(AppError::BackendUnavailable(_))));
    }

    #[tokio::test]
    async fn query_max_model_len_errors_on_empty_router_workers() {
        let app = axum::Router::new()
            .route(
                "/v1/models",
                axum::routing::get(|| async {
                    axum::Json(serde_json::json!({
                        "object": "list",
                        "data": [{"id": "router-model"}]
                    }))
                }),
            )
            .route(
                "/workers",
                axum::routing::get(|| async {
                    axum::Json(serde_json::json!({
                        "workers": [],
                        "total": 0
                    }))
                }),
            );
        let (server, backend_url) = start_app(app).await;

        let client = reqwest::Client::new();
        let result = query_max_model_len(&client, &backend_url).await;
        server.abort();

        assert!(matches!(result, Err(AppError::BackendUnavailable(_))));
    }

    #[tokio::test]
    async fn query_max_model_len_errors_when_worker_lacks_max_model_len() {
        let worker_app = axum::Router::new().route(
            "/v1/models",
            axum::routing::get(|| async {
                axum::Json(serde_json::json!({
                    "object": "list",
                    "data": [{"id": "worker-model"}]
                }))
            }),
        );
        let (worker_server, worker_url) = start_app(worker_app).await;

        let router_app = axum::Router::new()
            .route(
                "/v1/models",
                axum::routing::get(|| async {
                    axum::Json(serde_json::json!({
                        "object": "list",
                        "data": [{"id": "router-model"}]
                    }))
                }),
            )
            .route(
                "/workers",
                axum::routing::get(move || {
                    let worker_url = worker_url.clone();
                    async move {
                        axum::Json(serde_json::json!({
                            "workers": [{"url": worker_url}]
                        }))
                    }
                }),
            );
        let (router_server, router_url) = start_app(router_app).await;

        let client = reqwest::Client::new();
        let result = query_max_model_len(&client, &router_url).await;
        router_server.abort();
        worker_server.abort();

        assert!(matches!(result, Err(AppError::BackendUnavailable(_))));
    }

    #[tokio::test]
    async fn query_max_model_len_errors_on_malformed_workers_response() {
        let app = axum::Router::new()
            .route(
                "/v1/models",
                axum::routing::get(|| async {
                    axum::Json(serde_json::json!({
                        "object": "list",
                        "data": [{"id": "router-model"}]
                    }))
                }),
            )
            .route(
                "/workers",
                axum::routing::get(|| async {
                    axum::Json(serde_json::json!({
                        "workers": [{"id": "worker-without-url"}]
                    }))
                }),
            );
        let (server, backend_url) = start_app(app).await;

        let client = reqwest::Client::new();
        let result = query_max_model_len(&client, &backend_url).await;
        server.abort();

        assert!(matches!(result, Err(AppError::BackendUnavailable(_))));
    }

    #[tokio::test]
    async fn sglang_bad_request_error_body_is_reported_as_bad_request() {
        let app = axum::Router::new().route(
            "/generate",
            axum::routing::post(|| async {
                let body = serde_json::json!({
                    "error": {
                        "message": "Requested token count exceeds the model's maximum context length of 32768 tokens. You requested a total of 32798 tokens: 30 tokens from the input messages and 32768 tokens for the completion. Please reduce the number of tokens in the input messages or the completion to fit within the limit."
                    }
                });
                (axum::http::StatusCode::BAD_REQUEST, axum::Json(body))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let backend = SglangBackend {
            client: reqwest::Client::new(),
            url: format!("http://{addr}"),
        };
        let req = GenerateRequest {
            input_ids: vec![1, 2, 3],
            sampling_params: crate::sglang::SamplingParams {
                max_new_tokens: 32768,
                temperature: None,
                top_p: None,
                stop: None,
                frequency_penalty: None,
                presence_penalty: None,
            },
            return_logprob: true,
            return_routed_experts: false,
        };

        let result = backend.generate(&req).await;
        server.abort();

        let Err(AppError::BadRequestWithBackendError {
            message,
            backend_error,
        }) = result
        else {
            panic!("expected bad request error");
        };
        assert_eq!(message, "backend returned 400 Bad Request");
        assert!(
            backend_error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("32768 tokens"),
            "sglang error body should be preserved: {message}"
        );
    }
}
