use std::net::SocketAddr;
use std::sync::Arc;

use tokio::sync::oneshot;

use crate::routed_experts::RoutedExpertsMode;
use crate::{
    AppError, AppState, MultimodalTrainingPayloadMode, ResponseParser, backend, groups,
    load_model_with_options, router, training,
};

#[derive(Default)]
pub struct ServerConfig {
    pub backend_url: String,
    pub model: String,
    pub listen_addr: String,
    pub return_routed_experts: bool,
    pub routed_experts_mode: RoutedExpertsMode,
    pub sglang_group_cache_namespace: bool,
    pub multimodal_training_payload: MultimodalTrainingPayloadMode,
    pub response_parser: ResponseParser,
}

pub struct ServerHandle {
    state: AppState,
    listen_addr: String,
    local_addr: Option<SocketAddr>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    server_task: Option<tokio::task::JoinHandle<()>>,
}

impl ServerHandle {
    pub fn new(config: ServerConfig) -> Self {
        let backend = Arc::new(backend::SglangBackend {
            client: reqwest::Client::new(),
            url: config.backend_url.clone(),
            group_cache_namespace: config.sglang_group_cache_namespace,
        });
        Self::with_backend(config, backend)
    }

    pub fn with_backend(config: ServerConfig, backend: Arc<dyn backend::Backend>) -> Self {
        let mut state = load_model_with_options(
            &config.model,
            backend,
            config.return_routed_experts,
            config.routed_experts_mode,
            config.response_parser,
        );
        state.multimodal_training_payload = config.multimodal_training_payload;
        Self {
            state,
            listen_addr: config.listen_addr,
            local_addr: None,
            shutdown_tx: None,
            server_task: None,
        }
    }

    pub async fn start(&mut self) -> SocketAddr {
        let max_model_len = self
            .state
            .backend
            .max_model_len()
            .await
            .unwrap_or_else(|e| panic!("failed to query max_model_len from backend: {e}"));
        self.state.max_model_len = max_model_len;
        tracing::info!(max_model_len, "queried model context length from backend");

        let listener = tokio::net::TcpListener::bind(&self.listen_addr)
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        self.local_addr = Some(addr);

        let (tx, rx) = oneshot::channel::<()>();
        self.shutdown_tx = Some(tx);

        let app = router(self.state.clone());
        let handle = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await
                .unwrap();
        });
        self.server_task = Some(handle);

        tracing::info!("turnstile listening on {addr}");
        addr
    }

    pub async fn stop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.server_task.take() {
            let _ = handle.await;
        }
        self.local_addr = None;
    }

    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.local_addr
    }

    pub fn training_sequences(
        &self,
        group_id: &str,
    ) -> Result<Vec<training::TrainingSequence>, AppError> {
        let conversations = self
            .state
            .conversations
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        training::sequences_for_group(
            &conversations,
            group_id,
            &self.state.image_store,
            self.state.multimodal_training_payload,
        )
    }

    pub fn create_group(&self, max_trajectory_tokens: Option<u32>) -> Result<String, AppError> {
        let metadata = groups::GroupMetadata::new(max_trajectory_tokens, self.state.max_model_len)?;
        Ok(self
            .state
            .groups
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .create(metadata))
    }

    pub fn clear_group(&self, group_id: &str) {
        self.state
            .conversations
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .delete_group(group_id);
        self.state.image_store.release_group(group_id);
    }
}
