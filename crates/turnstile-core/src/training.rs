use axum::{Extension, Json, extract::State, http::StatusCode};
use serde::Serialize;

use crate::conversation::{Conversation, ConversationNode, ConversationSegment, ConversationStore};
use crate::routed_experts;
use crate::{AppState, GroupId};

/// A contiguous training sequence spanning one stored conversation.
#[derive(Debug, PartialEq, Serialize)]
pub struct TrainingSequence {
    pub tokens: Vec<u32>,
    pub logprobs: Vec<f64>,
    pub segment_info: Vec<SegmentInfo>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub weight_versions: Vec<(usize, String)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routed_experts: Option<String>,
}

pub type SegmentInfo = (bool, usize);

#[derive(Serialize)]
pub struct TrainingSequencesResponse {
    pub sequences: Vec<TrainingSequence>,
}

#[cfg(test)]
pub(crate) fn build_training_sequence(segments: &[ConversationSegment]) -> TrainingSequence {
    build_training_sequence_with_metadata(segments, None, &[])
}

pub(crate) fn push_segment_info(segment_info: &mut Vec<SegmentInfo>, is_output: bool, len: usize) {
    if len == 0 {
        return;
    }

    if let Some((last_is_output, last_len)) = segment_info.last_mut()
        && *last_is_output == is_output
    {
        *last_len += len;
        return;
    }

    segment_info.push((is_output, len));
}

fn build_training_sequence_with_metadata(
    segments: &[ConversationSegment],
    routed_expert_ids: Option<&[i32]>,
    weight_versions: &[(usize, String)],
) -> TrainingSequence {
    let token_len: usize = segments
        .iter()
        .map(|segment| match segment {
            ConversationSegment::Input { tokens, .. }
            | ConversationSegment::Output { tokens, .. } => tokens.len(),
        })
        .sum();
    let mut tokens = Vec::with_capacity(token_len);
    let mut logprobs = Vec::with_capacity(token_len);
    let mut segment_info = Vec::new();

    for segment in segments {
        match segment {
            ConversationSegment::Input {
                tokens: input_tokens,
                ..
            } => {
                tokens.extend_from_slice(input_tokens);
                logprobs.extend(std::iter::repeat_n(0.0, input_tokens.len()));
                push_segment_info(&mut segment_info, false, input_tokens.len());
            }
            ConversationSegment::Output {
                tokens: output_tokens,
                logprobs: output_logprobs,
                ..
            } => {
                assert_eq!(
                    output_tokens.len(),
                    output_logprobs.len(),
                    "output token/logprob length mismatch"
                );
                tokens.extend_from_slice(output_tokens);
                logprobs.extend_from_slice(output_logprobs);
                push_segment_info(&mut segment_info, true, output_tokens.len());
            }
        }
    }

    TrainingSequence {
        tokens,
        logprobs,
        segment_info,
        weight_versions: weight_versions.to_vec(),
        routed_experts: routed_expert_ids.map(routed_experts::encode),
    }
}

fn build_training_sequence_for_path(path: &[&ConversationNode]) -> TrainingSequence {
    let mut token_offset = 0;
    let mut last_input_start = 0;
    let mut weight_versions = Vec::new();
    let segments: Vec<_> = path.iter().map(|node| node.segment.clone()).collect();

    for node in path {
        match &node.segment {
            ConversationSegment::Input { tokens, .. } => {
                last_input_start = token_offset;
                token_offset += tokens.len();
            }
            ConversationSegment::Output { tokens, .. } => {
                if let Some(weight_version) = &node.weight_version
                    && weight_versions
                        .last()
                        .is_none_or(|(_, previous): &(usize, String)| previous != weight_version)
                {
                    weight_versions.push((last_input_start, weight_version.clone()));
                }
                token_offset += tokens.len();
            }
        }
    }

    let routed_expert_ids = path.last().and_then(|node| node.routed_experts.as_deref());
    build_training_sequence_with_metadata(&segments, routed_expert_ids, &weight_versions)
}

fn build_training_sequence_for_conversation(conversation: &Conversation) -> Vec<TrainingSequence> {
    conversation
        .leaf_paths()
        .into_iter()
        .map(|path| build_training_sequence_for_path(&path))
        .collect()
}

pub(crate) fn sequences_for_group(
    conversations: &ConversationStore,
    group_id: &str,
) -> Vec<TrainingSequence> {
    conversations
        .conversations()
        .iter()
        .filter(|conversation| conversation.group_id == group_id)
        .flat_map(build_training_sequence_for_conversation)
        .collect()
}

pub(crate) async fn training_sequences(
    State(state): State<AppState>,
    Extension(group_id): Extension<GroupId>,
) -> Json<TrainingSequencesResponse> {
    let conversations = state
        .conversations
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let sequences = sequences_for_group(&conversations, &group_id.0);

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
        .conversations
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .delete_group(&group_id.0);
    state.image_store.release_group(&group_id.0);
    StatusCode::NO_CONTENT
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conversation::{CompletedConversationTurn, ConversationMetadata, ConversationStore};
    use crate::normalized::NormalizedChatMessages;
    use crate::output::ToolCallFormat;

    #[test]
    fn input_output_segments_flatten_into_one_token_list() {
        let seq = build_training_sequence(&[
            ConversationSegment::Input {
                messages: NormalizedChatMessages::from(vec![
                    serde_json::json!({"role": "user", "content": "hi"}),
                ]),
                tokens: vec![1, 2, 3],
            },
            ConversationSegment::Output {
                messages: NormalizedChatMessages::from(vec![
                    serde_json::json!({"role": "assistant", "content": "hello"}),
                ]),
                tokens: vec![4, 5],
                logprobs: vec![-0.4, -0.5],
            },
        ]);
        assert_eq!(seq.tokens, vec![1, 2, 3, 4, 5]);
        assert_eq!(seq.segment_info, vec![(false, 3), (true, 2)]);
        assert_eq!(seq.logprobs, vec![0.0, 0.0, 0.0, -0.4, -0.5]);
    }

    #[test]
    fn input_output_input_output_segment_info_and_logprobs_align() {
        let seq = build_training_sequence(&[
            ConversationSegment::Input {
                messages: NormalizedChatMessages::default(),
                tokens: vec![1, 2],
            },
            ConversationSegment::Output {
                messages: NormalizedChatMessages::default(),
                tokens: vec![3],
                logprobs: vec![-0.3],
            },
            ConversationSegment::Input {
                messages: NormalizedChatMessages::default(),
                tokens: vec![4, 5],
            },
            ConversationSegment::Output {
                messages: NormalizedChatMessages::default(),
                tokens: vec![6, 7],
                logprobs: vec![-0.6, -0.7],
            },
        ]);

        assert_eq!(seq.tokens, vec![1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(
            seq.segment_info,
            vec![(false, 2), (true, 1), (false, 2), (true, 2)]
        );
        assert_eq!(seq.logprobs, vec![0.0, 0.0, -0.3, 0.0, 0.0, -0.6, -0.7]);
        assert_eq!(seq.tokens.len(), seq.logprobs.len());
        assert_eq!(
            seq.tokens.len(),
            seq.segment_info.iter().map(|(_, len)| *len).sum::<usize>()
        );
    }

    #[test]
    fn push_segment_info_merges_adjacent_runs() {
        let mut segment_info = Vec::new();
        push_segment_info(&mut segment_info, false, 0);
        push_segment_info(&mut segment_info, false, 2);
        push_segment_info(&mut segment_info, false, 3);
        push_segment_info(&mut segment_info, true, 1);
        push_segment_info(&mut segment_info, true, 2);
        push_segment_info(&mut segment_info, false, 1);
        assert_eq!(segment_info, vec![(false, 5), (true, 3), (false, 1)]);
    }

    #[test]
    fn filters_by_group_and_builds_segment_info() {
        let mut store = ConversationStore::default();
        store.start_completed_turn(
            "a".into(),
            "test".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![],
            vec![1, 2],
            vec![],
            vec![3],
            vec![-0.3],
            0,
        );
        store.start_completed_turn(
            "b".into(),
            "test".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![],
            vec![4],
            vec![],
            vec![5, 6],
            vec![-0.5, -0.6],
            0,
        );
        store.start_completed_turn(
            "a".into(),
            "test".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![],
            vec![7],
            vec![],
            vec![8],
            vec![-0.8],
            0,
        );

        let seqs = sequences_for_group(&store, "a");
        assert_eq!(seqs.len(), 2);

        assert_eq!(seqs[0].tokens, vec![1, 2, 3]);
        assert_eq!(seqs[0].segment_info, vec![(false, 2), (true, 1)]);
        assert_eq!(seqs[0].logprobs, vec![0.0, 0.0, -0.3]);

        assert_eq!(seqs[1].tokens, vec![7, 8]);
        assert_eq!(seqs[1].segment_info, vec![(false, 1), (true, 1)]);
        assert_eq!(seqs[1].logprobs, vec![0.0, -0.8]);
    }

    #[test]
    fn returns_empty_for_unknown_group() {
        let mut store = ConversationStore::default();
        store.start_completed_turn(
            "a".into(),
            "test".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![],
            vec![1],
            vec![],
            vec![2],
            vec![-0.2],
            0,
        );
        assert!(sequences_for_group(&store, "nonexistent").is_empty());
    }

    #[test]
    fn appended_turns_are_already_one_conversation() {
        let mut store = ConversationStore::default();
        let id = store.start_completed_turn(
            "a".into(),
            "test".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![],
            vec![1, 2, 3],
            vec![],
            vec![4, 5],
            vec![-0.4, -0.5],
            0,
        );
        assert!(store.append_completed_turn(
            id,
            vec![],
            vec![6, 7],
            vec![],
            vec![8, 9],
            vec![-0.8, -0.9],
            1,
        ));

        let seqs = sequences_for_group(&store, "a");
        assert_eq!(seqs.len(), 1);
        assert_eq!(seqs[0].tokens, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(
            seqs[0].segment_info,
            vec![(false, 3), (true, 2), (false, 2), (true, 2)]
        );
        assert_eq!(
            seqs[0].logprobs,
            vec![0.0, 0.0, 0.0, -0.4, -0.5, 0.0, 0.0, -0.8, -0.9]
        );
    }

    #[test]
    fn branch_paths_export_shared_prefix_with_each_leaf() {
        let mut store = ConversationStore::default();
        let first_id = store.start_completed_turn(
            "a".into(),
            "test".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![serde_json::json!({"role": "user", "content": "prompt"})],
            vec![1],
            vec![serde_json::json!({"role": "assistant", "content": "first"})],
            vec![2],
            vec![-0.2],
            0,
        );
        assert!(store.append_completed_turn(
            first_id,
            vec![serde_json::json!({"role": "user", "content": "again"})],
            vec![3],
            vec![serde_json::json!({"role": "assistant", "content": "blue"})],
            vec![4],
            vec![-0.4],
            1,
        ));

        let matched = store
            .find_longest_prefix(
                "a",
                "test",
                None,
                ToolCallFormat::QwenToolCall,
                &NormalizedChatMessages::from(vec![
                    serde_json::json!({"role": "user", "content": "prompt"}),
                    serde_json::json!({"role": "assistant", "content": "first"}),
                    serde_json::json!({"role": "user", "content": "again"}),
                ]),
            )
            .unwrap();
        assert_eq!(matched.tokens, vec![1, 2, 3]);

        assert!(store.append_completed_turn(
            matched.id,
            vec![],
            vec![],
            vec![serde_json::json!({"role": "assistant", "content": "yellow"})],
            vec![5],
            vec![-0.5],
            2,
        ));

        let seqs = sequences_for_group(&store, "a");
        assert_eq!(seqs.len(), 2);
        assert_eq!(seqs[0].tokens, vec![1, 2, 3, 4]);
        assert_eq!(seqs[1].tokens, vec![1, 2, 3, 5]);
        assert_eq!(
            seqs[0].segment_info,
            vec![(false, 1), (true, 1), (false, 1), (true, 1)]
        );
        assert_eq!(
            seqs[1].segment_info,
            vec![(false, 1), (true, 1), (false, 1), (true, 1)]
        );
        assert_eq!(seqs[1].logprobs, vec![0.0, -0.2, 0.0, -0.5]);
    }

    #[test]
    fn training_sequence_exposes_conversation_routed_experts() {
        let mut store = ConversationStore::default();
        store.start_conversation(
            ConversationMetadata {
                group_id: "a".into(),
                model: "test".into(),
                tools: None,
                tool_call_format: ToolCallFormat::QwenToolCall,
            },
            CompletedConversationTurn {
                input_messages: NormalizedChatMessages::default(),
                input_tokens: vec![1, 2],
                output_messages: NormalizedChatMessages::default(),
                output_tokens: vec![3],
                logprobs: vec![-0.3],
                routed_experts: Some(vec![1, 2]),
                weight_version: None,
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp: 0,
            },
        );

        let seqs = sequences_for_group(&store, "a");
        assert_eq!(seqs.len(), 1);
        assert_eq!(seqs[0].routed_experts.as_deref(), Some("AQAAAAIAAAA="));
    }

    #[test]
    fn appended_turn_routed_experts_overwrite_previous_value() {
        let mut store = ConversationStore::default();
        let id = store.start_conversation(
            ConversationMetadata {
                group_id: "a".into(),
                model: "test".into(),
                tools: None,
                tool_call_format: ToolCallFormat::QwenToolCall,
            },
            CompletedConversationTurn {
                input_messages: NormalizedChatMessages::default(),
                input_tokens: vec![1, 2],
                output_messages: NormalizedChatMessages::default(),
                output_tokens: vec![3],
                logprobs: vec![-0.3],
                routed_experts: Some(vec![1, 2]),
                weight_version: None,
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp: 0,
            },
        );
        assert!(store.append_turn(
            id,
            CompletedConversationTurn {
                input_messages: NormalizedChatMessages::default(),
                input_tokens: vec![4],
                output_messages: NormalizedChatMessages::default(),
                output_tokens: vec![5],
                logprobs: vec![-0.5],
                routed_experts: Some(vec![1, 2, 3]),
                weight_version: None,
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp: 1,
            },
        ));

        let seqs = sequences_for_group(&store, "a");
        assert_eq!(seqs.len(), 1);
        assert_eq!(seqs[0].routed_experts.as_deref(), Some("AQAAAAIAAAADAAAA"));
    }

    #[test]
    fn appended_turn_weight_versions_record_turn_start_offsets() {
        let mut store = ConversationStore::default();
        let id = store.start_conversation(
            ConversationMetadata {
                group_id: "a".into(),
                model: "test".into(),
                tools: None,
                tool_call_format: ToolCallFormat::QwenToolCall,
            },
            CompletedConversationTurn {
                input_messages: NormalizedChatMessages::default(),
                input_tokens: vec![1, 2],
                output_messages: NormalizedChatMessages::default(),
                output_tokens: vec![3],
                logprobs: vec![-0.3],
                routed_experts: None,
                weight_version: Some("default".into()),
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp: 0,
            },
        );
        assert!(store.append_turn(
            id,
            CompletedConversationTurn {
                input_messages: NormalizedChatMessages::default(),
                input_tokens: vec![4, 5],
                output_messages: NormalizedChatMessages::default(),
                output_tokens: vec![6],
                logprobs: vec![-0.6],
                routed_experts: None,
                weight_version: Some("2".into()),
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp: 1,
            },
        ));

        let seqs = sequences_for_group(&store, "a");
        assert_eq!(seqs.len(), 1);
        assert_eq!(
            seqs[0].weight_versions,
            vec![(0, "default".into()), (3, "2".into())]
        );
    }

    #[test]
    fn interleaved_conversations_stay_independent() {
        let mut store = ConversationStore::default();
        let a_id = store.start_completed_turn(
            "g".into(),
            "test".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![],
            vec![1, 2, 3],
            vec![],
            vec![4, 5],
            vec![-0.4, -0.5],
            0,
        );
        let b_id = store.start_completed_turn(
            "g".into(),
            "test".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![],
            vec![10, 20, 30],
            vec![],
            vec![40, 50],
            vec![-0.1, -0.2],
            1,
        );
        assert!(store.append_completed_turn(
            a_id,
            vec![],
            vec![6, 7],
            vec![],
            vec![8, 9],
            vec![-0.8, -0.9],
            2,
        ));
        assert!(store.append_completed_turn(
            b_id,
            vec![],
            vec![60, 70],
            vec![],
            vec![80, 90],
            vec![-0.3, -0.4],
            3,
        ));

        let seqs = sequences_for_group(&store, "g");
        assert_eq!(
            seqs.len(),
            2,
            "should merge into 2 sequences, got {}",
            seqs.len()
        );

        // Sequence A: merged from A1 + A2
        assert_eq!(seqs[0].tokens, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(
            seqs[0].segment_info,
            vec![(false, 3), (true, 2), (false, 2), (true, 2)]
        );
        assert_eq!(
            seqs[0].logprobs,
            vec![0.0, 0.0, 0.0, -0.4, -0.5, 0.0, 0.0, -0.8, -0.9]
        );

        // Sequence B: merged from B1 + B2
        assert_eq!(seqs[1].tokens, vec![10, 20, 30, 40, 50, 60, 70, 80, 90]);
        assert_eq!(
            seqs[1].segment_info,
            vec![(false, 3), (true, 2), (false, 2), (true, 2)]
        );
        assert_eq!(
            seqs[1].logprobs,
            vec![0.0, 0.0, 0.0, -0.1, -0.2, 0.0, 0.0, -0.3, -0.4]
        );
    }

    #[test]
    fn separate_conversations_stay_separate() {
        let mut store = ConversationStore::default();
        store.start_completed_turn(
            "a".into(),
            "test".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![],
            vec![1, 2],
            vec![],
            vec![3],
            vec![-0.3],
            0,
        );
        store.start_completed_turn(
            "a".into(),
            "test".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![],
            vec![10, 20],
            vec![],
            vec![30],
            vec![-0.1],
            1,
        );

        let seqs = sequences_for_group(&store, "a");
        assert_eq!(seqs.len(), 2);
    }

    #[test]
    fn prior_output_tokens_are_preserved_without_retokenizing_later_prompts() {
        let mut store = ConversationStore::default();
        let non_roundtrippable_output = vec![42, 43, 44];
        let id = store.start_completed_turn(
            "a".into(),
            "test".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![serde_json::json!({"role": "user", "content": "prompt"})],
            vec![1],
            vec![serde_json::json!({"role": "assistant", "content": "different text"})],
            non_roundtrippable_output.clone(),
            vec![-0.42, -0.43, -0.44],
            0,
        );
        assert!(store.append_completed_turn(
            id,
            vec![serde_json::json!({"role": "user", "content": "followup"})],
            vec![100],
            vec![serde_json::json!({"role": "assistant", "content": "answer"})],
            vec![200],
            vec![-0.2],
            1,
        ));

        let seq = &sequences_for_group(&store, "a")[0];
        assert_eq!(&seq.tokens[1..4], non_roundtrippable_output.as_slice());
        assert_eq!(
            seq.tokens,
            vec![1, 42, 43, 44, 100, 200],
            "flattening should use stored output token ids verbatim"
        );
    }
}
