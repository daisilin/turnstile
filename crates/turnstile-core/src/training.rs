use std::str::FromStr;
use std::sync::Arc;

use axum::{Extension, Json, extract::State, http::StatusCode};
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

use crate::conversation::{Conversation, ConversationNode, ConversationSegment, ConversationStore};
use crate::error::AppError;
use crate::image_store::{ImageRef, ImageStore};
use crate::processor::{
    ProcessedMultimodalData, ProcessedMultimodalPayload, QwenVlProcessedImageData,
};
use crate::routed_experts;
use crate::{AppState, GroupId};

#[pyclass(eq, eq_int, rename_all = "SCREAMING_SNAKE_CASE")]
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MultimodalTrainingPayloadMode {
    RawImageDataOnly,
    ProcessedImageDataOnly,
    #[default]
    RawAndProcessedImageData,
}

#[pymethods]
impl MultimodalTrainingPayloadMode {
    #[getter]
    pub fn value(&self) -> &'static str {
        self.as_str()
    }

    fn __str__(&self) -> &'static str {
        self.as_str()
    }
}

impl MultimodalTrainingPayloadMode {
    pub fn include_raw_image_data(self) -> bool {
        matches!(
            self,
            Self::RawImageDataOnly | Self::RawAndProcessedImageData
        )
    }

    pub fn include_processed_image_data(self) -> bool {
        matches!(
            self,
            Self::ProcessedImageDataOnly | Self::RawAndProcessedImageData
        )
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::RawImageDataOnly => "raw_image_data_only",
            Self::ProcessedImageDataOnly => "processed_image_data_only",
            Self::RawAndProcessedImageData => "raw_and_processed_image_data",
        }
    }
}

impl FromStr for MultimodalTrainingPayloadMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "raw_image_data_only" => Ok(Self::RawImageDataOnly),
            "processed_image_data_only" => Ok(Self::ProcessedImageDataOnly),
            "raw_and_processed_image_data" => Ok(Self::RawAndProcessedImageData),
            _ => Err(format!(
                "unknown multimodal training payload mode {value:?}; expected one of raw_image_data_only, processed_image_data_only, raw_and_processed_image_data"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TrainingImage {
    pub image_ref_hex: String,
    #[serde(serialize_with = "serialize_bytes_as_base64")]
    pub bytes: Vec<u8>,
}

fn serialize_bytes_as_base64<S: serde::Serializer>(
    bytes: &[u8],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    use base64::Engine;
    serializer.serialize_str(&base64::engine::general_purpose::STANDARD.encode(bytes))
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TrainingProcessedImage {
    pub image_ref_hex: String,
    pub processor_family: String,
    pub image_grid_thw: Vec<u32>,
    pub pixel_values_shape: Vec<usize>,
    #[serde(serialize_with = "serialize_bytes_as_base64")]
    pub pixel_values_fp32: Vec<u8>,
}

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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<TrainingImage>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub processed_images: Vec<TrainingProcessedImage>,
}

pub type SegmentInfo = (bool, usize);

#[derive(Serialize)]
pub struct TrainingSequencesResponse {
    pub sequences: Vec<TrainingSequence>,
}

#[cfg(test)]
pub(crate) fn build_training_sequence(segments: &[ConversationSegment]) -> TrainingSequence {
    build_training_sequence_with_metadata(segments, None, &[], Vec::new(), Vec::new())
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
    images: Vec<TrainingImage>,
    processed_images: Vec<TrainingProcessedImage>,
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
        images,
        processed_images,
    }
}

fn collect_image_refs_for_path(path: &[&ConversationNode]) -> Vec<ImageRef> {
    let mut out = Vec::new();
    for node in path {
        let messages = match &node.segment {
            ConversationSegment::Input { messages, .. } => messages,
            ConversationSegment::Output { .. } => continue,
        };
        out.extend(messages.image_refs());
    }
    out
}

fn training_images_for_refs(
    image_store: &ImageStore,
    refs: &[ImageRef],
) -> Result<Vec<TrainingImage>, AppError> {
    let mut out = Vec::with_capacity(refs.len());
    for image_ref in refs {
        let Some(bytes) = image_store.get(image_ref) else {
            return Err(AppError::Internal(format!(
                "image_store missing bytes for ref {}",
                image_ref.to_hex()
            )));
        };
        out.push(TrainingImage {
            image_ref_hex: image_ref.to_hex(),
            bytes: bytes.to_vec(),
        });
    }
    Ok(out)
}

fn qwen_vl_processed_image_to_training(p: QwenVlProcessedImageData) -> TrainingProcessedImage {
    TrainingProcessedImage {
        image_ref_hex: p.image_ref.to_hex(),
        processor_family: "qwen_vl".to_string(),
        image_grid_thw: p.image_grid_thw,
        pixel_values_shape: p.pixel_values_shape,
        pixel_values_fp32: p.pixel_values_fp32,
    }
}

fn processed_image_to_training(p: ProcessedMultimodalData) -> TrainingProcessedImage {
    match p.payload {
        ProcessedMultimodalPayload::QwenVlImage(image) => {
            qwen_vl_processed_image_to_training(image)
        }
    }
}

fn processed_images_for_path(path: &[&ConversationNode]) -> Vec<TrainingProcessedImage> {
    path.iter()
        .flat_map(|node| match &node.segment {
            ConversationSegment::Input {
                processed_multimodal_data,
                ..
            } => processed_multimodal_data.as_slice(),
            ConversationSegment::Output { .. } => &[],
        })
        .cloned()
        .map(processed_image_to_training)
        .collect()
}

fn build_training_sequence_for_path(
    path: &[&ConversationNode],
    image_store: &Arc<ImageStore>,
    multimodal_payload_mode: MultimodalTrainingPayloadMode,
) -> Result<TrainingSequence, AppError> {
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

    let image_refs = collect_image_refs_for_path(path);
    let images = if multimodal_payload_mode.include_raw_image_data() {
        training_images_for_refs(image_store, &image_refs)?
    } else {
        Vec::new()
    };
    let processed_images = if multimodal_payload_mode.include_processed_image_data() {
        processed_images_for_path(path)
    } else {
        Vec::new()
    };

    let routed_expert_ids = path.last().and_then(|node| node.routed_experts.as_deref());
    Ok(build_training_sequence_with_metadata(
        &segments,
        routed_expert_ids,
        &weight_versions,
        images,
        processed_images,
    ))
}

fn build_training_sequence_for_conversation(
    conversation: &Conversation,
    image_store: &Arc<ImageStore>,
    multimodal_payload_mode: MultimodalTrainingPayloadMode,
) -> Result<Vec<TrainingSequence>, AppError> {
    conversation
        .leaf_paths()
        .into_iter()
        .map(|path| build_training_sequence_for_path(&path, image_store, multimodal_payload_mode))
        .collect()
}

pub(crate) fn sequences_for_group(
    conversations: &ConversationStore,
    group_id: &str,
    image_store: &Arc<ImageStore>,
    multimodal_payload_mode: MultimodalTrainingPayloadMode,
) -> Result<Vec<TrainingSequence>, AppError> {
    let mut out = Vec::new();
    for conversation in conversations
        .conversations()
        .iter()
        .filter(|conversation| conversation.group_id == group_id)
    {
        out.extend(build_training_sequence_for_conversation(
            conversation,
            image_store,
            multimodal_payload_mode,
        )?);
    }
    Ok(out)
}

pub(crate) async fn training_sequences(
    State(state): State<AppState>,
    Extension(group_id): Extension<GroupId>,
) -> Result<Json<TrainingSequencesResponse>, AppError> {
    let conversations = state
        .conversations
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let sequences = sequences_for_group(
        &conversations,
        &group_id.0,
        &state.image_store,
        state.multimodal_training_payload,
    )?;

    tracing::info!(
        group_id = %group_id.0,
        sequence_count = sequences.len(),
        "training sequences retrieved"
    );

    Ok(Json(TrainingSequencesResponse { sequences }))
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
    use crate::ResponseParser;
    use crate::conversation::{CompletedConversationTurn, ConversationMetadata, ConversationStore};
    use crate::normalized::NormalizedChatMessages;
    use crate::output::ModelChatFormat;
    use crate::processor::{
        ProcessedMultimodalData, ProcessedMultimodalPayload, QwenVlProcessedImageData,
    };
    use async_openai::types::chat::ChatCompletionRequestMessage;

    fn sequences_for_group(store: &ConversationStore, group_id: &str) -> Vec<TrainingSequence> {
        let image_store = Arc::new(ImageStore::default());
        sequences_for_group_with_store_and_mode(
            store,
            group_id,
            &image_store,
            MultimodalTrainingPayloadMode::RawAndProcessedImageData,
        )
    }

    fn sequences_for_group_with_store_and_mode(
        store: &ConversationStore,
        group_id: &str,
        image_store: &Arc<ImageStore>,
        mode: MultimodalTrainingPayloadMode,
    ) -> Vec<TrainingSequence> {
        super::sequences_for_group(store, group_id, image_store, mode)
            .expect("test fixture: training sequences should build")
    }

    fn image_messages(image_store: &Arc<ImageStore>) -> (NormalizedChatMessages, ImageRef) {
        let messages_json = serde_json::json!([
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,c2FtZS1pbWFnZQ=="
                        }
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,c2FtZS1pbWFnZQ=="
                        }
                    }
                ]
            }
        ]);
        let messages: Vec<ChatCompletionRequestMessage> =
            serde_json::from_value(messages_json).unwrap();
        let normalized =
            NormalizedChatMessages::from_oai_for_group(messages, image_store, "g").unwrap();
        let image_refs = normalized.image_refs();
        assert_eq!(image_refs.len(), 2);
        assert_eq!(image_refs[0], image_refs[1]);
        (normalized, image_refs[0])
    }

    fn qwen_processed(image_ref: ImageRef, byte: u8) -> ProcessedMultimodalData {
        ProcessedMultimodalData {
            payload: ProcessedMultimodalPayload::QwenVlImage(QwenVlProcessedImageData {
                image_ref,
                pixel_values_fp32: vec![byte; 4],
                pixel_values_shape: vec![1],
                image_grid_thw: vec![1, 1, 1],
            }),
        }
    }

    #[test]
    fn input_output_segments_flatten_into_one_token_list() {
        let seq = build_training_sequence(&[
            ConversationSegment::Input {
                messages: NormalizedChatMessages::from(vec![
                    serde_json::json!({"role": "user", "content": "hi"}),
                ]),
                tokens: vec![1, 2, 3],
                processed_multimodal_data: Vec::new(),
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
                processed_multimodal_data: Vec::new(),
            },
            ConversationSegment::Output {
                messages: NormalizedChatMessages::default(),
                tokens: vec![3],
                logprobs: vec![-0.3],
            },
            ConversationSegment::Input {
                messages: NormalizedChatMessages::default(),
                tokens: vec![4, 5],
                processed_multimodal_data: Vec::new(),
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
    fn multimodal_payload_mode_parses_expected_values() {
        assert_eq!(
            "raw_image_data_only".parse::<MultimodalTrainingPayloadMode>(),
            Ok(MultimodalTrainingPayloadMode::RawImageDataOnly)
        );
        assert_eq!(
            "processed_image_data_only".parse::<MultimodalTrainingPayloadMode>(),
            Ok(MultimodalTrainingPayloadMode::ProcessedImageDataOnly)
        );
        assert_eq!(
            "raw_and_processed_image_data".parse::<MultimodalTrainingPayloadMode>(),
            Ok(MultimodalTrainingPayloadMode::RawAndProcessedImageData)
        );
        assert!(
            "processed_tensors"
                .parse::<MultimodalTrainingPayloadMode>()
                .is_err(),
            "old tensor terminology should not parse as a supported mode"
        );
    }

    #[test]
    fn multimodal_payload_mode_controls_occurrence_ordered_training_data() {
        let image_store = Arc::new(ImageStore::default());
        let (messages, image_ref) = image_messages(&image_store);

        let mut store = ConversationStore::default();
        store.start_conversation(
            ConversationMetadata {
                group_id: "g".into(),
                model: "test".into(),
                tools: None,
                model_chat_format: ModelChatFormat::Qwen,
                response_parser: ResponseParser::default(),
            },
            CompletedConversationTurn {
                input_messages: messages,
                input_tokens: vec![1, 2],
                input_processed_multimodal_data: vec![
                    qwen_processed(image_ref, 7),
                    qwen_processed(image_ref, 9),
                ],
                output_messages: NormalizedChatMessages::default(),
                output_tokens: vec![3],
                logprobs: vec![-0.3],
                routed_experts: None,
                weight_version: None,
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp: 0,
            },
        );

        let both = sequences_for_group_with_store_and_mode(
            &store,
            "g",
            &image_store,
            MultimodalTrainingPayloadMode::RawAndProcessedImageData,
        );
        assert_eq!(both.len(), 1);
        assert_eq!(
            both[0].images,
            vec![
                TrainingImage {
                    image_ref_hex: image_ref.to_hex(),
                    bytes: b"same-image".to_vec(),
                },
                TrainingImage {
                    image_ref_hex: image_ref.to_hex(),
                    bytes: b"same-image".to_vec(),
                },
            ],
            "raw image data should preserve duplicate prompt occurrences"
        );
        assert_eq!(
            both[0].processed_images,
            vec![
                TrainingProcessedImage {
                    image_ref_hex: image_ref.to_hex(),
                    processor_family: "qwen_vl".to_string(),
                    image_grid_thw: vec![1, 1, 1],
                    pixel_values_shape: vec![1],
                    pixel_values_fp32: vec![7; 4],
                },
                TrainingProcessedImage {
                    image_ref_hex: image_ref.to_hex(),
                    processor_family: "qwen_vl".to_string(),
                    image_grid_thw: vec![1, 1, 1],
                    pixel_values_shape: vec![1],
                    pixel_values_fp32: vec![9; 4],
                },
            ],
            "processed image data should come from stored request-time data in occurrence order"
        );

        let raw_only = sequences_for_group_with_store_and_mode(
            &store,
            "g",
            &image_store,
            MultimodalTrainingPayloadMode::RawImageDataOnly,
        );
        assert_eq!(raw_only[0].images, both[0].images);
        assert_eq!(
            raw_only[0].processed_images,
            Vec::<TrainingProcessedImage>::new()
        );

        let processed_only = sequences_for_group_with_store_and_mode(
            &store,
            "g",
            &image_store,
            MultimodalTrainingPayloadMode::ProcessedImageDataOnly,
        );
        assert_eq!(processed_only[0].images, Vec::<TrainingImage>::new());
        assert_eq!(processed_only[0].processed_images, both[0].processed_images);
    }

    #[test]
    fn filters_by_group_and_builds_segment_info() {
        let mut store = ConversationStore::default();
        store.start_completed_turn(
            "a".into(),
            "test".into(),
            None,
            ModelChatFormat::Qwen,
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
            ModelChatFormat::Qwen,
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
            ModelChatFormat::Qwen,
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
            ModelChatFormat::Qwen,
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
            ModelChatFormat::Qwen,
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
            ModelChatFormat::Qwen,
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
                ModelChatFormat::Qwen,
                ResponseParser::default(),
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
                model_chat_format: ModelChatFormat::Qwen,
                response_parser: ResponseParser::default(),
            },
            CompletedConversationTurn {
                input_messages: NormalizedChatMessages::default(),
                input_tokens: vec![1, 2],
                input_processed_multimodal_data: Vec::new(),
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
                model_chat_format: ModelChatFormat::Qwen,
                response_parser: ResponseParser::default(),
            },
            CompletedConversationTurn {
                input_messages: NormalizedChatMessages::default(),
                input_tokens: vec![1, 2],
                input_processed_multimodal_data: Vec::new(),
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
                input_processed_multimodal_data: Vec::new(),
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
                model_chat_format: ModelChatFormat::Qwen,
                response_parser: ResponseParser::default(),
            },
            CompletedConversationTurn {
                input_messages: NormalizedChatMessages::default(),
                input_tokens: vec![1, 2],
                input_processed_multimodal_data: Vec::new(),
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
                input_processed_multimodal_data: Vec::new(),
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
            ModelChatFormat::Qwen,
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
            ModelChatFormat::Qwen,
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
            ModelChatFormat::Qwen,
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
            ModelChatFormat::Qwen,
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
            ModelChatFormat::Qwen,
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
