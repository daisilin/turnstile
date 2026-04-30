use axum::{Extension, Json, extract::State};
use serde::Serialize;

use crate::{AppState, GroupId};

/// A single training sequence combining prompt and completion tokens.
/// `tokens` is the full concatenation of input and output token IDs.
/// `mask` marks which positions are output tokens (true) vs input (false).
/// This flat layout lets us later merge multiple request/response turns
/// into one contiguous training sequence.
#[derive(Serialize)]
pub struct TrainingSequence {
    pub tokens: Vec<u32>,
    pub logprobs: Vec<f64>,
    pub mask: Vec<bool>,
}

#[derive(Serialize)]
pub struct TrainingSequencesResponse {
    pub sequences: Vec<TrainingSequence>,
}

pub async fn training_sequences(
    State(state): State<AppState>,
    Extension(group_id): Extension<GroupId>,
) -> Json<TrainingSequencesResponse> {
    let log = state
        .request_log
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let sequences = log
        .iter()
        .filter(|r| r.group_id == group_id.0)
        .map(|r| {
            let input_len = r.input_tokens.len();
            let output_len = r.output_tokens.len();
            let mut tokens = Vec::with_capacity(input_len + output_len);
            tokens.extend_from_slice(&r.input_tokens);
            tokens.extend_from_slice(&r.output_tokens);
            let mut mask = vec![false; input_len + output_len];
            mask[input_len..].fill(true);
            TrainingSequence {
                tokens,
                logprobs: r.logprobs.clone(),
                mask,
            }
        })
        .collect();
    Json(TrainingSequencesResponse { sequences })
}
