use std::future::Future;
use std::pin::Pin;

use crate::error::AppError;
use crate::sglang::{GenerateRequest, GenerateResponse, ModelsResponse};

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

    models
        .data
        .first()
        .map(|m| m.max_model_len)
        .ok_or_else(|| AppError::BackendUnavailable("/v1/models returned empty data".into()))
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
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let client = reqwest::Client::new();
        let result = query_max_model_len(&client, &format!("http://{addr}")).await;
        server.abort();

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
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let client = reqwest::Client::new();
        let result = query_max_model_len(&client, &format!("http://{addr}")).await;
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
