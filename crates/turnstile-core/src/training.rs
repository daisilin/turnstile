use axum::{Extension, Json, extract::State, http::StatusCode};
use serde::Serialize;

use crate::{AppState, GroupId, RequestRecord};

/// A contiguous training sequence spanning one or more conversation turns.
/// Multi-turn conversations whose input prefixes overlap are merged automatically.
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
    let mut sequences: Vec<TrainingSequence> = Vec::new();
    for r in log.iter().filter(|r| r.group_id == group_id) {
        let merge_idx = sequences
            .iter()
            .position(|prev| r.input_tokens.starts_with(&prev.tokens));
        if let Some(idx) = merge_idx {
            let prev = &mut sequences[idx];
            let overlap_len = prev.tokens.len();
            let new_input = &r.input_tokens[overlap_len..];
            prev.tokens.extend_from_slice(new_input);
            prev.logprobs
                .extend(std::iter::repeat_n(0.0, new_input.len()));
            prev.mask
                .extend(std::iter::repeat_n(false, new_input.len()));
            prev.tokens.extend_from_slice(&r.output_tokens);
            prev.logprobs.extend_from_slice(&r.logprobs);
            prev.mask
                .extend(std::iter::repeat_n(true, r.output_tokens.len()));
        } else {
            sequences.push(build_training_sequence(r));
        }
    }
    sequences
}

pub(crate) async fn training_sequences(
    State(state): State<AppState>,
    Extension(group_id): Extension<GroupId>,
) -> Json<TrainingSequencesResponse> {
    let log = state.request_log.lock().unwrap_or_else(|e| e.into_inner());
    let sequences = sequences_for_group(&log, &group_id.0);

    tracing::info!(
        group_id = %group_id.0,
        sequence_count = sequences.len(),
        "training sequences retrieved"
    );

    Json(TrainingSequencesResponse { sequences })
}

pub(crate) async fn delete_training_sequences(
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

    #[test]
    fn merges_overlapping_turns() {
        let log = vec![
            RequestRecord {
                group_id: "a".into(),
                model: "test".into(),
                input_tokens: vec![1, 2, 3],
                output_tokens: vec![4, 5],
                logprobs: vec![-0.4, -0.5],
                timestamp: 0,
            },
            RequestRecord {
                group_id: "a".into(),
                model: "test".into(),
                input_tokens: vec![1, 2, 3, 4, 5, 6, 7],
                output_tokens: vec![8, 9],
                logprobs: vec![-0.8, -0.9],
                timestamp: 1,
            },
        ];

        let seqs = sequences_for_group(&log, "a");
        assert_eq!(seqs.len(), 1);
        assert_eq!(seqs[0].tokens, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(
            seqs[0].mask,
            vec![false, false, false, true, true, false, false, true, true]
        );
        assert_eq!(
            seqs[0].logprobs,
            vec![0.0, 0.0, 0.0, -0.4, -0.5, 0.0, 0.0, -0.8, -0.9]
        );
    }

    #[test]
    fn interleaved_conversations_merge_independently() {
        let log = vec![
            // A turn 1: input [1,2,3], output [4,5]
            RequestRecord {
                group_id: "g".into(),
                model: "test".into(),
                input_tokens: vec![1, 2, 3],
                output_tokens: vec![4, 5],
                logprobs: vec![-0.4, -0.5],
                timestamp: 0,
            },
            // B turn 1: input [10,20,30], output [40,50]
            RequestRecord {
                group_id: "g".into(),
                model: "test".into(),
                input_tokens: vec![10, 20, 30],
                output_tokens: vec![40, 50],
                logprobs: vec![-0.1, -0.2],
                timestamp: 1,
            },
            // A turn 2: extends A1 (prefix = A1's full tokens [1,2,3,4,5])
            RequestRecord {
                group_id: "g".into(),
                model: "test".into(),
                input_tokens: vec![1, 2, 3, 4, 5, 6, 7],
                output_tokens: vec![8, 9],
                logprobs: vec![-0.8, -0.9],
                timestamp: 2,
            },
            // B turn 2: extends B1 (prefix = B1's full tokens [10,20,30,40,50])
            RequestRecord {
                group_id: "g".into(),
                model: "test".into(),
                input_tokens: vec![10, 20, 30, 40, 50, 60, 70],
                output_tokens: vec![80, 90],
                logprobs: vec![-0.3, -0.4],
                timestamp: 3,
            },
        ];

        let seqs = sequences_for_group(&log, "g");
        assert_eq!(
            seqs.len(),
            2,
            "should merge into 2 sequences, got {}",
            seqs.len()
        );

        // Sequence A: merged from A1 + A2
        assert_eq!(seqs[0].tokens, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(
            seqs[0].mask,
            vec![false, false, false, true, true, false, false, true, true]
        );
        assert_eq!(
            seqs[0].logprobs,
            vec![0.0, 0.0, 0.0, -0.4, -0.5, 0.0, 0.0, -0.8, -0.9]
        );

        // Sequence B: merged from B1 + B2
        assert_eq!(seqs[1].tokens, vec![10, 20, 30, 40, 50, 60, 70, 80, 90]);
        assert_eq!(
            seqs[1].mask,
            vec![false, false, false, true, true, false, false, true, true]
        );
        assert_eq!(
            seqs[1].logprobs,
            vec![0.0, 0.0, 0.0, -0.1, -0.2, 0.0, 0.0, -0.3, -0.4]
        );
    }

    #[test]
    fn non_overlapping_turns_stay_separate() {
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
                group_id: "a".into(),
                model: "test".into(),
                input_tokens: vec![10, 20],
                output_tokens: vec![30],
                logprobs: vec![-0.1],
                timestamp: 1,
            },
        ];

        let seqs = sequences_for_group(&log, "a");
        assert_eq!(seqs.len(), 2);
    }
}
