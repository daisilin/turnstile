use std::future::Future;
use std::pin::Pin;

use crate::error::AppError;
use crate::sglang::{GenerateRequest, GenerateResponse};

pub trait Backend: Send + Sync {
    fn generate<'a>(
        &'a self,
        req: &'a GenerateRequest,
    ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse, AppError>> + Send + 'a>>;
}

pub struct HttpBackend {
    pub(crate) client: reqwest::Client,
    pub(crate) url: String,
}

impl Backend for HttpBackend {
    fn generate<'a>(
        &'a self,
        req: &'a GenerateRequest,
    ) -> Pin<Box<dyn Future<Output = Result<GenerateResponse, AppError>> + Send + 'a>> {
        Box::pin(async move {
            let resp = self
                .client
                .post(format!("{}/generate", self.url))
                .json(req)
                .send()
                .await
                .map_err(|e| {
                    AppError::BackendUnavailable(format!("backend request failed: {e}"))
                })?;

            resp.json().await.map_err(|e| {
                AppError::BackendUnavailable(format!("backend response parse error: {e}"))
            })
        })
    }
}
