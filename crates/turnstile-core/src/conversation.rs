use async_openai::types::chat::ChatCompletionRequestMessage;
use serde_json::Value;

use crate::output::ToolCallFormat;
use crate::routed_experts::{self, RoutedExperts};

/// OpenAI chat messages after local canonicalization for prefix matching.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct CanonicalChatMessages(Vec<ChatCompletionRequestMessage>);

impl CanonicalChatMessages {
    pub(crate) fn as_slice(&self) -> &[ChatCompletionRequestMessage] {
        &self.0
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn starts_with(&self, prefix: &Self) -> bool {
        self.0.starts_with(prefix.as_slice())
    }

    pub(crate) fn suffix_from(&self, prefix_len: usize) -> Self {
        Self(self.0[prefix_len..].to_vec())
    }

    fn extend_from(&mut self, other: &Self) {
        self.0.extend_from_slice(other.as_slice());
    }
}

impl From<Vec<ChatCompletionRequestMessage>> for CanonicalChatMessages {
    fn from(messages: Vec<ChatCompletionRequestMessage>) -> Self {
        Self(messages)
    }
}

#[cfg(test)]
impl From<Vec<Value>> for CanonicalChatMessages {
    fn from(messages: Vec<Value>) -> Self {
        serde_json::from_value::<Vec<ChatCompletionRequestMessage>>(Value::Array(messages))
            .expect("canonical message test fixture should use OpenAI chat message shape")
            .into()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ConversationSegment {
    Input {
        messages: CanonicalChatMessages,
        tokens: Vec<u32>,
    },
    Output {
        messages: CanonicalChatMessages,
        tokens: Vec<u32>,
        logprobs: Vec<f64>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Conversation {
    pub(crate) id: u64,
    pub(crate) group_id: String,
    pub(crate) model: String,
    pub(crate) tools: Option<Value>,
    pub(crate) tool_call_format: ToolCallFormat,
    pub(crate) routed_experts: Option<RoutedExperts>,
    pub(crate) weight_versions: Vec<(usize, String)>,
    pub(crate) created_at: u64,
    pub(crate) updated_at: u64,
    pub(crate) segments: Vec<ConversationSegment>,
}

impl Conversation {
    pub(crate) fn flattened_tokens(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for segment in &self.segments {
            match segment {
                ConversationSegment::Input { tokens, .. }
                | ConversationSegment::Output { tokens, .. } => out.extend_from_slice(tokens),
            }
        }
        out
    }

    fn has_settings(&self, settings: ConversationSettings<'_>) -> bool {
        self.group_id == settings.group_id
            && self.model == settings.model
            && self.tools.as_ref() == settings.tools
            && self.tool_call_format == settings.tool_call_format
    }

    fn canonical_messages(&self) -> CanonicalChatMessages {
        let mut messages = CanonicalChatMessages::default();
        for segment in &self.segments {
            match segment {
                ConversationSegment::Input {
                    messages: segment_messages,
                    ..
                }
                | ConversationSegment::Output {
                    messages: segment_messages,
                    ..
                } => messages.extend_from(segment_messages),
            }
        }
        messages
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ConversationSettings<'a> {
    group_id: &'a str,
    model: &'a str,
    tools: Option<&'a Value>,
    tool_call_format: ToolCallFormat,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ConversationMatch {
    pub(crate) id: u64,
    pub(crate) prefix_len: usize,
    pub(crate) tokens: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ConversationTarget {
    New,
    Append(u64),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PendingConversationTurn {
    pub(crate) target: ConversationTarget,
    pub(crate) group_id: String,
    pub(crate) model: String,
    pub(crate) tools: Option<Value>,
    pub(crate) tool_call_format: ToolCallFormat,
    pub(crate) all_input_messages: CanonicalChatMessages,
    pub(crate) input_messages: CanonicalChatMessages,
    pub(crate) input_tokens: Vec<u32>,
    pub(crate) full_input_tokens: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ConversationMetadata {
    pub(crate) group_id: String,
    pub(crate) model: String,
    pub(crate) tools: Option<Value>,
    pub(crate) tool_call_format: ToolCallFormat,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CompletedConversationTurn {
    pub(crate) input_messages: CanonicalChatMessages,
    pub(crate) input_tokens: Vec<u32>,
    pub(crate) output_messages: CanonicalChatMessages,
    pub(crate) output_tokens: Vec<u32>,
    pub(crate) logprobs: Vec<f64>,
    pub(crate) routed_experts: Option<RoutedExperts>,
    pub(crate) weight_version: Option<String>,
    pub(crate) timestamp: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ConversationStore {
    conversations: Vec<Conversation>,
    next_id: u64,
}

impl ConversationStore {
    pub(crate) fn conversations(&self) -> &[Conversation] {
        &self.conversations
    }

    pub(crate) fn find_longest_prefix(
        &self,
        group_id: &str,
        model: &str,
        tools: Option<&Value>,
        tool_call_format: ToolCallFormat,
        messages: &CanonicalChatMessages,
    ) -> Option<ConversationMatch> {
        let settings = ConversationSettings {
            group_id,
            model,
            tools,
            tool_call_format,
        };

        self.conversations
            .iter()
            .filter_map(|conversation| {
                if !conversation.has_settings(settings) {
                    return None;
                }

                let conversation_messages = conversation.canonical_messages();
                let prefix_len = conversation_messages.len();
                (prefix_len <= messages.len() && messages.starts_with(&conversation_messages))
                    .then_some((conversation, prefix_len))
            })
            .max_by_key(|(_, prefix_len)| *prefix_len)
            .map(|(conversation, prefix_len)| ConversationMatch {
                id: conversation.id,
                prefix_len,
                tokens: conversation.flattened_tokens(),
            })
    }

    pub(crate) fn start_conversation(
        &mut self,
        metadata: ConversationMetadata,
        turn: CompletedConversationTurn,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let CompletedConversationTurn {
            input_messages,
            input_tokens,
            output_messages,
            output_tokens,
            logprobs,
            routed_experts,
            weight_version,
            timestamp,
        } = turn;
        let weight_versions = weight_version
            .map(|version| vec![(0, version)])
            .unwrap_or_default();

        self.conversations.push(Conversation {
            id,
            group_id: metadata.group_id,
            model: metadata.model,
            tools: metadata.tools,
            tool_call_format: metadata.tool_call_format,
            routed_experts,
            weight_versions,
            created_at: timestamp,
            updated_at: timestamp,
            segments: vec![
                ConversationSegment::Input {
                    messages: input_messages,
                    tokens: input_tokens,
                },
                ConversationSegment::Output {
                    messages: output_messages,
                    tokens: output_tokens,
                    logprobs,
                },
            ],
        });

        id
    }

    pub(crate) fn append_turn(
        &mut self,
        conversation_id: u64,
        turn: CompletedConversationTurn,
    ) -> bool {
        let Some(conversation) = self
            .conversations
            .iter_mut()
            .find(|conversation| conversation.id == conversation_id)
        else {
            return false;
        };

        if !routed_experts::incoming_extends_previous(
            conversation.routed_experts.as_deref(),
            turn.routed_experts.as_deref(),
        ) {
            return false;
        }

        let CompletedConversationTurn {
            input_messages,
            input_tokens,
            output_messages,
            output_tokens,
            logprobs,
            routed_experts,
            weight_version,
            timestamp,
        } = turn;

        let weight_version_offset = conversation.flattened_tokens().len();
        conversation.updated_at = timestamp;
        conversation.routed_experts = routed_experts;
        if let Some(weight_version) = weight_version
            && conversation
                .weight_versions
                .last()
                .is_none_or(|(_, previous)| previous != &weight_version)
        {
            conversation
                .weight_versions
                .push((weight_version_offset, weight_version));
        }
        conversation.segments.push(ConversationSegment::Input {
            messages: input_messages,
            tokens: input_tokens,
        });
        conversation.segments.push(ConversationSegment::Output {
            messages: output_messages,
            tokens: output_tokens,
            logprobs,
        });
        true
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_completed_turn(
        &mut self,
        group_id: String,
        model: String,
        tools: Option<Value>,
        tool_call_format: ToolCallFormat,
        input_messages: Vec<Value>,
        input_tokens: Vec<u32>,
        output_messages: Vec<Value>,
        output_tokens: Vec<u32>,
        logprobs: Vec<f64>,
        timestamp: u64,
    ) -> u64 {
        self.start_conversation(
            ConversationMetadata {
                group_id,
                model,
                tools,
                tool_call_format,
            },
            CompletedConversationTurn {
                input_messages: input_messages.into(),
                input_tokens,
                output_messages: output_messages.into(),
                output_tokens,
                logprobs,
                routed_experts: None,
                weight_version: None,
                timestamp,
            },
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_completed_turn(
        &mut self,
        conversation_id: u64,
        input_messages: Vec<Value>,
        input_tokens: Vec<u32>,
        output_messages: Vec<Value>,
        output_tokens: Vec<u32>,
        logprobs: Vec<f64>,
        timestamp: u64,
    ) -> bool {
        self.append_turn(
            conversation_id,
            CompletedConversationTurn {
                input_messages: input_messages.into(),
                input_tokens,
                output_messages: output_messages.into(),
                output_tokens,
                logprobs,
                routed_experts: None,
                weight_version: None,
                timestamp,
            },
        )
    }

    pub(crate) fn delete_group(&mut self, group_id: &str) {
        self.conversations
            .retain(|conversation| conversation.group_id != group_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> Value {
        serde_json::json!({"role": role, "content": content})
    }

    fn messages(messages: Vec<Value>) -> CanonicalChatMessages {
        messages.into()
    }

    fn store_with_one_conversation() -> ConversationStore {
        let mut store = ConversationStore::default();
        store.start_completed_turn(
            "g".into(),
            "model-a".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![msg("user", "hello")],
            vec![1, 2],
            vec![msg("assistant", "hi")],
            vec![3, 4],
            vec![-0.3, -0.4],
            10,
        );
        store
    }

    #[test]
    fn starts_new_conversation_when_no_prefix_matches() {
        let store = store_with_one_conversation();
        let incoming = messages(vec![msg("user", "different")]);

        assert!(
            store
                .find_longest_prefix(
                    "g",
                    "model-a",
                    None,
                    ToolCallFormat::QwenToolCall,
                    &incoming
                )
                .is_none()
        );
    }

    #[test]
    fn appends_input_and_output_deltas_when_prefix_matches() {
        let mut store = store_with_one_conversation();
        let incoming = messages(vec![
            msg("user", "hello"),
            msg("assistant", "hi"),
            msg("user", "again"),
        ]);
        let matched = store
            .find_longest_prefix(
                "g",
                "model-a",
                None,
                ToolCallFormat::QwenToolCall,
                &incoming,
            )
            .unwrap();

        assert_eq!(matched.prefix_len, 2);
        assert_eq!(matched.tokens, vec![1, 2, 3, 4]);

        assert!(store.append_completed_turn(
            matched.id,
            vec![msg("user", "again")],
            vec![5, 6],
            vec![msg("assistant", "done")],
            vec![7],
            vec![-0.7],
            11,
        ));

        let conversation = &store.conversations()[0];
        assert_eq!(
            conversation.canonical_messages(),
            messages(vec![
                msg("user", "hello"),
                msg("assistant", "hi"),
                msg("user", "again"),
                msg("assistant", "done")
            ])
        );
        assert_eq!(conversation.flattened_tokens(), vec![1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(conversation.updated_at, 11);
    }

    #[test]
    fn longest_prefix_wins() {
        let mut store = ConversationStore::default();
        store.start_completed_turn(
            "g".into(),
            "model-a".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![msg("user", "hello")],
            vec![1],
            vec![msg("assistant", "hi")],
            vec![2],
            vec![-0.2],
            10,
        );
        store.start_completed_turn(
            "g".into(),
            "model-a".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![
                msg("user", "hello"),
                msg("assistant", "hi"),
                msg("user", "next"),
            ],
            vec![1, 2, 3],
            vec![msg("assistant", "there")],
            vec![4],
            vec![-0.4],
            11,
        );

        let incoming = messages(vec![
            msg("user", "hello"),
            msg("assistant", "hi"),
            msg("user", "next"),
            msg("assistant", "there"),
            msg("user", "more"),
        ]);
        let matched = store
            .find_longest_prefix(
                "g",
                "model-a",
                None,
                ToolCallFormat::QwenToolCall,
                &incoming,
            )
            .unwrap();

        assert_eq!(matched.prefix_len, 4);
        assert_eq!(matched.tokens, vec![1, 2, 3, 4]);
    }

    #[test]
    fn interleaved_conversations_in_one_group_remain_separate() {
        let mut store = ConversationStore::default();
        let a_id = store.start_completed_turn(
            "g".into(),
            "model-a".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![msg("user", "a")],
            vec![1],
            vec![msg("assistant", "a1")],
            vec![2],
            vec![-0.2],
            10,
        );
        let b_id = store.start_completed_turn(
            "g".into(),
            "model-a".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![msg("user", "b")],
            vec![10],
            vec![msg("assistant", "b1")],
            vec![20],
            vec![-0.2],
            11,
        );

        assert!(store.append_completed_turn(
            a_id,
            vec![msg("user", "a2")],
            vec![3],
            vec![msg("assistant", "a3")],
            vec![4],
            vec![-0.4],
            12,
        ));

        assert_eq!(store.conversations().len(), 2);
        assert_eq!(store.conversations()[0].id, a_id);
        assert_eq!(
            store.conversations()[0].flattened_tokens(),
            vec![1, 2, 3, 4]
        );
        assert_eq!(store.conversations()[1].id, b_id);
        assert_eq!(store.conversations()[1].flattened_tokens(), vec![10, 20]);
    }

    #[test]
    fn tools_model_group_and_format_mismatches_do_not_merge() {
        let tools = serde_json::json!([{"type": "function"}]);
        let mut store = ConversationStore::default();
        store.start_completed_turn(
            "g".into(),
            "model-a".into(),
            Some(tools.clone()),
            ToolCallFormat::QwenToolCall,
            vec![msg("user", "hello")],
            vec![1],
            vec![msg("assistant", "hi")],
            vec![2],
            vec![-0.2],
            10,
        );
        let incoming = messages(vec![
            msg("user", "hello"),
            msg("assistant", "hi"),
            msg("user", "next"),
        ]);

        assert!(
            store
                .find_longest_prefix(
                    "other",
                    "model-a",
                    Some(&tools),
                    ToolCallFormat::QwenToolCall,
                    &incoming
                )
                .is_none()
        );
        assert!(
            store
                .find_longest_prefix(
                    "g",
                    "model-b",
                    Some(&tools),
                    ToolCallFormat::QwenToolCall,
                    &incoming
                )
                .is_none()
        );
        assert!(
            store
                .find_longest_prefix(
                    "g",
                    "model-a",
                    None,
                    ToolCallFormat::QwenToolCall,
                    &incoming
                )
                .is_none()
        );
        assert!(
            store
                .find_longest_prefix(
                    "g",
                    "model-a",
                    Some(&tools),
                    ToolCallFormat::Qwen3ToolCall,
                    &incoming
                )
                .is_none()
        );
    }

    #[test]
    fn append_accepts_routed_experts_when_incoming_extends_previous() {
        let mut store = ConversationStore::default();
        let id = store.start_conversation(
            ConversationMetadata {
                group_id: "g".into(),
                model: "model-a".into(),
                tools: None,
                tool_call_format: ToolCallFormat::QwenToolCall,
            },
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "hello")]),
                input_tokens: vec![1],
                output_messages: messages(vec![msg("assistant", "hi")]),
                output_tokens: vec![2],
                logprobs: vec![-0.2],
                routed_experts: Some(vec![1, 2]),
                weight_version: None,
                timestamp: 10,
            },
        );

        assert!(store.append_turn(
            id,
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "again")]),
                input_tokens: vec![3],
                output_messages: messages(vec![msg("assistant", "done")]),
                output_tokens: vec![4],
                logprobs: vec![-0.4],
                routed_experts: Some(vec![1, 2, 3]),
                weight_version: None,
                timestamp: 11,
            },
        ));

        let conversation = &store.conversations()[0];
        assert_eq!(conversation.routed_experts, Some(vec![1, 2, 3]));
        assert_eq!(conversation.flattened_tokens(), vec![1, 2, 3, 4]);
    }

    #[test]
    fn append_rejects_routed_experts_when_incoming_diverges_from_previous() {
        let mut store = ConversationStore::default();
        let id = store.start_conversation(
            ConversationMetadata {
                group_id: "g".into(),
                model: "model-a".into(),
                tools: None,
                tool_call_format: ToolCallFormat::QwenToolCall,
            },
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "hello")]),
                input_tokens: vec![1],
                output_messages: messages(vec![msg("assistant", "hi")]),
                output_tokens: vec![2],
                logprobs: vec![-0.2],
                routed_experts: Some(vec![1, 2]),
                weight_version: None,
                timestamp: 10,
            },
        );
        let before = store.conversations()[0].clone();

        assert!(!store.append_turn(
            id,
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "again")]),
                input_tokens: vec![3],
                output_messages: messages(vec![msg("assistant", "done")]),
                output_tokens: vec![4],
                logprobs: vec![-0.4],
                routed_experts: Some(vec![9, 2, 3]),
                weight_version: None,
                timestamp: 11,
            },
        ));

        assert_eq!(store.conversations()[0], before);
    }

    #[test]
    fn append_keeps_existing_behavior_when_routed_experts_are_missing() {
        let mut store = ConversationStore::default();
        let id = store.start_conversation(
            ConversationMetadata {
                group_id: "g".into(),
                model: "model-a".into(),
                tools: None,
                tool_call_format: ToolCallFormat::QwenToolCall,
            },
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "hello")]),
                input_tokens: vec![1],
                output_messages: messages(vec![msg("assistant", "hi")]),
                output_tokens: vec![2],
                logprobs: vec![-0.2],
                routed_experts: Some(vec![1, 2]),
                weight_version: None,
                timestamp: 10,
            },
        );

        assert!(store.append_turn(
            id,
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "again")]),
                input_tokens: vec![3],
                output_messages: messages(vec![msg("assistant", "done")]),
                output_tokens: vec![4],
                logprobs: vec![-0.4],
                routed_experts: None,
                weight_version: None,
                timestamp: 11,
            },
        ));

        let conversation = &store.conversations()[0];
        assert_eq!(conversation.routed_experts, None);
        assert_eq!(conversation.flattened_tokens(), vec![1, 2, 3, 4]);
    }

    #[test]
    fn delete_clears_group_conversations() {
        let mut store = ConversationStore::default();
        store.start_completed_turn(
            "g".into(),
            "model-a".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![msg("user", "hello")],
            vec![1],
            vec![msg("assistant", "hi")],
            vec![2],
            vec![-0.2],
            10,
        );
        store.start_completed_turn(
            "other".into(),
            "model-a".into(),
            None,
            ToolCallFormat::QwenToolCall,
            vec![msg("user", "hello")],
            vec![3],
            vec![msg("assistant", "hi")],
            vec![4],
            vec![-0.4],
            10,
        );

        store.delete_group("g");

        assert_eq!(store.conversations().len(), 1);
        assert_eq!(store.conversations()[0].group_id, "other");
    }
}
