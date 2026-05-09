use std::future::Future;
use std::pin::Pin;

use crate::error::AppError;
use crate::sglang::{GenerateRequest, GenerateResponse};

tokio::task_local! {
    static BACKEND_REQUEST_RID: String;
}

pub trait Backend: Send + Sync {
    fn generate<'a>(
        &'a self,
        req: &'a GenerateRequest,
    ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse, AppError>> + Send + 'a>>;

    fn abort_request<'a>(&'a self, rid: &'a str) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>>;
}

pub struct SglangBackend {
    pub(crate) client: reqwest::Client,
    pub(crate) url: String,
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
