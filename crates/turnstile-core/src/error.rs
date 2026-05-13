use std::fmt;

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Serialize;

#[derive(Debug)]
pub enum AppError {
    BadRequest(String),
    BadRequestWithBackendError {
        message: String,
        backend_error: serde_json::Value,
    },
    BackendUnavailable(String),
    BackendUnavailableWithBackendError {
        message: String,
        backend_error: serde_json::Value,
    },
    NotFound(String),
    Internal(String),
}

#[derive(Serialize)]
struct ErrorBody {
    error: ErrorDetail,
}

#[derive(Serialize)]
struct ErrorDetail {
    r#type: &'static str,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    backend_error: Option<serde_json::Value>,
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AppError::BadRequest(msg) => write!(f, "[bad_request] {msg}"),
            AppError::BadRequestWithBackendError { message, .. } => {
                write!(f, "[bad_request] {message}")
            }
            AppError::BackendUnavailable(msg) => write!(f, "[backend_unavailable] {msg}"),
            AppError::BackendUnavailableWithBackendError { message, .. } => {
                write!(f, "[backend_unavailable] {message}")
            }
            AppError::NotFound(msg) => write!(f, "[not_found] {msg}"),
            AppError::Internal(msg) => write!(f, "[internal_error] {msg}"),
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        tracing::error!("{self}");

        let (status, type_str, message, backend_error) = match self {
            AppError::BadRequest(msg) => (StatusCode::BAD_REQUEST, "bad_request", msg, None),
            AppError::BadRequestWithBackendError {
                message,
                backend_error,
            } => (
                StatusCode::BAD_REQUEST,
                "bad_request",
                message,
                Some(backend_error),
            ),
            AppError::BackendUnavailable(msg) => {
                (StatusCode::BAD_GATEWAY, "backend_unavailable", msg, None)
            }
            AppError::BackendUnavailableWithBackendError {
                message,
                backend_error,
            } => (
                StatusCode::BAD_GATEWAY,
                "backend_unavailable",
                message,
                Some(backend_error),
            ),
            AppError::NotFound(msg) => (StatusCode::NOT_FOUND, "not_found", msg, None),
            AppError::Internal(msg) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                msg,
                None,
            ),
        };

        let body = ErrorBody {
            error: ErrorDetail {
                r#type: type_str,
                message,
                backend_error,
            },
        };

        (status, Json(body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;

    async fn assert_error_response(
        error: AppError,
        expected_status: StatusCode,
        expected_type: &str,
        expected_message: &str,
    ) {
        let response = error.into_response();
        assert_eq!(response.status(), expected_status);

        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["type"], expected_type);
        assert_eq!(json["error"]["message"], expected_message);
    }

    #[tokio::test]
    async fn bad_request_response() {
        assert_error_response(
            AppError::BadRequest("test message".into()),
            StatusCode::BAD_REQUEST,
            "bad_request",
            "test message",
        )
        .await;
    }

    #[tokio::test]
    async fn backend_unavailable_response() {
        assert_error_response(
            AppError::BackendUnavailable("connection refused".into()),
            StatusCode::BAD_GATEWAY,
            "backend_unavailable",
            "connection refused",
        )
        .await;
    }

    #[tokio::test]
    async fn not_found_response() {
        assert_error_response(
            AppError::NotFound("unknown group id: abc".into()),
            StatusCode::NOT_FOUND,
            "not_found",
            "unknown group id: abc",
        )
        .await;
    }

    #[tokio::test]
    async fn bad_request_with_backend_error_response() {
        let response = AppError::BadRequestWithBackendError {
            message: "backend returned 400 Bad Request".into(),
            backend_error: serde_json::json!({
                "error": {
                    "message": "too many tokens"
                }
            }),
        }
        .into_response();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);

        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["type"], "bad_request");
        assert_eq!(json["error"]["message"], "backend returned 400 Bad Request");
        assert_eq!(
            json["error"]["backend_error"]["error"]["message"],
            "too many tokens"
        );
    }

    #[tokio::test]
    async fn internal_error_response() {
        assert_error_response(
            AppError::Internal("tokenizer failed".into()),
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            "tokenizer failed",
        )
        .await;
    }
}
