use axum::{Extension, Json, extract::State, http::StatusCode};
use serde::Serialize;

use crate::{AppState, GroupId, RequestRecord};

/// A single training sequence combining prompt and completion tokens.
/// `tokens` is the full concatenation of input and output token IDs.
/// `mask` marks which positions are output tokens (true) vs input (false).
/// This flat layout lets us later merge multiple request/response turns
/// into one contiguous training sequence.
#[derive(Debug, PartialEq, Serialize)]
pub struct TrainingSequence {
    pub tokens: Vec<u32>,
    pub logprobs: Vec<f64>,
    pub mask: Vec<bool>,
}

#[derive(Serialize)]
pub struct TrainingSequencesResponse {
    pub sequences: Vec<TrainingSequence>,
}

fn build_training_sequence(record: &RequestRecord) -> TrainingSequence {
    let input_len = record.input_tokens.len();
    let output_len = record.output_tokens.len();
    let mut tokens = Vec::with_capacity(input_len + output_len);
    tokens.extend_from_slice(&record.input_tokens);
    tokens.extend_from_slice(&record.output_tokens);
    let mut mask = vec![false; input_len + output_len];
    mask[input_len..].fill(true);
    let mut logprobs = vec![0.0; input_len];
    logprobs.extend_from_slice(&record.logprobs);
    TrainingSequence {
        tokens,
        logprobs,
        mask,
    }
}

pub fn sequences_for_group(log: &[RequestRecord], group_id: &str) -> Vec<TrainingSequence> {
    log.iter()
        .filter(|r| r.group_id == group_id)
        .map(build_training_sequence)
        .collect()
}

pub async fn training_sequences(
    State(state): State<AppState>,
    Extension(group_id): Extension<GroupId>,
) -> Json<TrainingSequencesResponse> {
    let log = state
        .request_log
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let sequences = sequences_for_group(&log, &group_id.0);
    Json(TrainingSequencesResponse { sequences })
}

pub async fn delete_training_sequences(
    State(state): State<AppState>,
    Extension(group_id): Extension<GroupId>,
) -> StatusCode {
    state
        .request_log
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|r| r.group_id != group_id.0);
    StatusCode::NO_CONTENT
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_sequence_concatenates_tokens_and_masks_output() {
        let seq = build_training_sequence(&RequestRecord {
            group_id: "a".into(),
            model: "test".into(),
            input_tokens: vec![1, 2, 3],
            output_tokens: vec![4, 5],
            logprobs: vec![-0.4, -0.5],
            timestamp: 0,
        });
        assert_eq!(seq.tokens, vec![1, 2, 3, 4, 5]);
        assert_eq!(seq.mask, vec![false, false, false, true, true]);
        assert_eq!(seq.logprobs, vec![0.0, 0.0, 0.0, -0.4, -0.5]);
    }

    #[test]
    fn build_sequence_handles_empty_output() {
        let seq = build_training_sequence(&RequestRecord {
            group_id: "a".into(),
            model: "test".into(),
            input_tokens: vec![1, 2],
            output_tokens: vec![],
            logprobs: vec![],
            timestamp: 0,
        });
        assert_eq!(seq.tokens, vec![1, 2]);
        assert_eq!(seq.mask, vec![false, false]);
        assert_eq!(seq.logprobs, vec![0.0, 0.0]);
    }

    #[test]
    fn filters_by_group_and_builds_mask() {
        let log = vec![
            RequestRecord {
                group_id: "a".into(),
                model: "test".into(),
                input_tokens: vec![1, 2],
                output_tokens: vec![3],
                logprobs: vec![-0.3],
                timestamp: 0,
            },
            RequestRecord {
                group_id: "b".into(),
                model: "test".into(),
                input_tokens: vec![4],
                output_tokens: vec![5, 6],
                logprobs: vec![-0.5, -0.6],
                timestamp: 0,
            },
            RequestRecord {
                group_id: "a".into(),
                model: "test".into(),
                input_tokens: vec![7],
                output_tokens: vec![8],
                logprobs: vec![-0.8],
                timestamp: 0,
            },
        ];

        let seqs = sequences_for_group(&log, "a");
        assert_eq!(seqs.len(), 2);

        assert_eq!(seqs[0].tokens, vec![1, 2, 3]);
        assert_eq!(seqs[0].mask, vec![false, false, true]);
        assert_eq!(seqs[0].logprobs, vec![0.0, 0.0, -0.3]);

        assert_eq!(seqs[1].tokens, vec![7, 8]);
        assert_eq!(seqs[1].mask, vec![false, true]);
        assert_eq!(seqs[1].logprobs, vec![0.0, -0.8]);
    }

    #[test]
    fn returns_empty_for_unknown_group() {
        let log = vec![RequestRecord {
            group_id: "a".into(),
            model: "test".into(),
            input_tokens: vec![1],
            output_tokens: vec![2],
            logprobs: vec![-0.2],
            timestamp: 0,
        }];
        assert!(sequences_for_group(&log, "nonexistent").is_empty());
    }
}
