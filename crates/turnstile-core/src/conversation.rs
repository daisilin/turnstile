use serde_json::Value;

use crate::ResponseParser;
use crate::normalized::NormalizedChatMessages;
use crate::output::ModelChatFormat;
use crate::processor::ProcessedMultimodalData;
use crate::routed_experts::{self, RoutedExperts, RoutedExpertsMode};

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ConversationSegment {
    Input {
        messages: NormalizedChatMessages,
        tokens: Vec<u32>,
        processed_multimodal_data: Vec<ProcessedMultimodalData>,
    },
    Output {
        messages: NormalizedChatMessages,
        tokens: Vec<u32>,
        logprobs: Vec<f64>,
    },
}

impl ConversationSegment {
    pub(crate) fn messages(&self) -> &NormalizedChatMessages {
        match self {
            Self::Input { messages, .. } | Self::Output { messages, .. } => messages,
        }
    }

    pub(crate) fn tokens(&self) -> &[u32] {
        match self {
            Self::Input { tokens, .. } | Self::Output { tokens, .. } => tokens,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Conversation {
    pub(crate) id: u64,
    pub(crate) group_id: String,
    pub(crate) model: String,
    pub(crate) tools: Option<Value>,
    pub(crate) model_chat_format: ModelChatFormat,
    pub(crate) response_parser: ResponseParser,
    pub(crate) created_at: u64,
    pub(crate) updated_at: u64,
    roots: Vec<u64>,
    nodes: Vec<ConversationNode>,
}

impl Conversation {
    #[cfg(test)]
    pub(crate) fn flattened_tokens(&self) -> Vec<u32> {
        self.leaf_paths()
            .into_iter()
            .next()
            .map(|path| Self::tokens_for_nodes(&path))
            .unwrap_or_default()
    }

    fn has_settings(&self, settings: ConversationSettings<'_>) -> bool {
        self.group_id == settings.group_id
            && self.model == settings.model
            && self.tools.as_ref() == settings.tools
            && self.model_chat_format == settings.model_chat_format
            && self.response_parser == settings.response_parser
    }

    #[cfg(test)]
    pub(crate) fn canonical_messages(&self) -> NormalizedChatMessages {
        self.leaf_paths()
            .into_iter()
            .next()
            .map(|path| Self::messages_for_nodes(&path))
            .unwrap_or_default()
    }

    pub(crate) fn leaf_paths(&self) -> Vec<Vec<&ConversationNode>> {
        self.leaf_path_indices()
            .into_iter()
            .map(|indices| {
                indices
                    .into_iter()
                    .map(|index| &self.nodes[index])
                    .collect()
            })
            .collect()
    }

    fn leaf_path_indices(&self) -> Vec<Vec<usize>> {
        let mut paths = Vec::new();
        for root_id in &self.roots {
            let mut path = Vec::new();
            self.collect_leaf_paths(*root_id, &mut path, &mut paths);
        }
        paths
    }

    fn collect_leaf_paths(&self, node_id: u64, path: &mut Vec<usize>, paths: &mut Vec<Vec<usize>>) {
        let Some(index) = self.node_index(node_id) else {
            return;
        };

        path.push(index);
        if self.nodes[index].children.is_empty() {
            paths.push(path.clone());
        } else {
            for child_id in self.nodes[index].children.clone() {
                self.collect_leaf_paths(child_id, path, paths);
            }
        }
        path.pop();
    }

    fn path_indices_to_node(&self, node_id: u64) -> Option<Vec<usize>> {
        let mut path = Vec::new();
        let mut current = Some(node_id);

        while let Some(current_id) = current {
            let index = self.node_index(current_id)?;
            path.push(index);
            current = self.nodes[index].parent;
        }

        path.reverse();
        Some(path)
    }

    fn path_nodes_to_node(&self, node_id: u64) -> Option<Vec<&ConversationNode>> {
        let path = self.path_indices_to_node(node_id)?;
        Some(path.into_iter().map(|index| &self.nodes[index]).collect())
    }

    fn messages_for_path(&self, path: &[usize]) -> NormalizedChatMessages {
        let messages = path
            .iter()
            .flat_map(|index| self.nodes[*index].segment.messages().as_slice())
            .cloned()
            .collect();

        NormalizedChatMessages(messages)
    }

    fn tokens_for_path(&self, path: &[usize]) -> Vec<u32> {
        path.iter()
            .flat_map(|index| self.nodes[*index].segment.tokens())
            .copied()
            .collect()
    }

    fn processed_multimodal_data_for_path(&self, path: &[usize]) -> Vec<ProcessedMultimodalData> {
        path.iter()
            .flat_map(|index| match &self.nodes[*index].segment {
                ConversationSegment::Input {
                    processed_multimodal_data,
                    ..
                } => processed_multimodal_data.as_slice(),
                ConversationSegment::Output { .. } => &[],
            })
            .cloned()
            .collect()
    }

    #[cfg(test)]
    fn messages_for_nodes(nodes: &[&ConversationNode]) -> NormalizedChatMessages {
        let messages = nodes
            .iter()
            .flat_map(|node| node.segment.messages().as_slice())
            .cloned()
            .collect();

        NormalizedChatMessages(messages)
    }

    #[cfg(test)]
    fn tokens_for_nodes(nodes: &[&ConversationNode]) -> Vec<u32> {
        nodes
            .iter()
            .flat_map(|node| node.segment.tokens())
            .copied()
            .collect()
    }

    fn contains_node(&self, node_id: u64) -> bool {
        self.node_index(node_id).is_some()
    }

    fn node_index(&self, node_id: u64) -> Option<usize> {
        self.nodes.iter().position(|node| node.id == node_id)
    }

    fn routed_experts_at(&self, node_id: u64) -> Option<Option<RoutedExperts>> {
        let path = self.path_nodes_to_node(node_id)?;
        path.last().map(|node| node.routed_experts.clone())
    }

    fn path_is_resumable(&self, path: &[usize]) -> bool {
        path.iter().all(|index| self.nodes[*index].resumable)
    }

    fn node_is_resumable(&self, node_id: u64) -> bool {
        self.path_indices_to_node(node_id)
            .is_some_and(|path| self.path_is_resumable(&path))
    }

    fn push_node(&mut self, node: ConversationNode) {
        if let Some(parent_id) = node.parent {
            let parent_index = self
                .node_index(parent_id)
                .expect("parent node must exist before child is inserted");
            self.nodes[parent_index].children.push(node.id);
        } else {
            self.roots.push(node.id);
        }
        self.nodes.push(node);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ConversationNode {
    pub(crate) id: u64,
    pub(crate) parent: Option<u64>,
    pub(crate) segment: ConversationSegment,
    pub(crate) children: Vec<u64>,
    pub(crate) routed_experts: Option<RoutedExperts>,
    pub(crate) weight_version: Option<String>,
    pub(crate) resumable: bool,
    pub(crate) needs_assistant_close: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ConversationSettings<'a> {
    group_id: &'a str,
    model: &'a str,
    tools: Option<&'a Value>,
    model_chat_format: ModelChatFormat,
    response_parser: ResponseParser,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ConversationMatch {
    pub(crate) id: u64,
    pub(crate) prefix_len: usize,
    pub(crate) tokens: Vec<u32>,
    pub(crate) processed_multimodal_data: Vec<ProcessedMultimodalData>,
    pub(crate) needs_assistant_close: bool,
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
    pub(crate) model_chat_format: ModelChatFormat,
    pub(crate) response_parser: ResponseParser,
    pub(crate) all_input_messages: NormalizedChatMessages,
    pub(crate) input_messages: NormalizedChatMessages,
    pub(crate) input_tokens: Vec<u32>,
    pub(crate) input_processed_multimodal_data: Vec<ProcessedMultimodalData>,
    pub(crate) full_input_tokens: Vec<u32>,
    pub(crate) full_input_processed_multimodal_data: Vec<ProcessedMultimodalData>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ConversationMetadata {
    pub(crate) group_id: String,
    pub(crate) model: String,
    pub(crate) tools: Option<Value>,
    pub(crate) model_chat_format: ModelChatFormat,
    pub(crate) response_parser: ResponseParser,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CompletedConversationTurn {
    pub(crate) input_messages: NormalizedChatMessages,
    pub(crate) input_tokens: Vec<u32>,
    pub(crate) input_processed_multimodal_data: Vec<ProcessedMultimodalData>,
    pub(crate) output_messages: NormalizedChatMessages,
    pub(crate) output_tokens: Vec<u32>,
    pub(crate) logprobs: Vec<f64>,
    pub(crate) routed_experts: Option<RoutedExperts>,
    pub(crate) weight_version: Option<String>,
    pub(crate) output_resumable: bool,
    pub(crate) output_needs_assistant_close: bool,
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
        model_chat_format: ModelChatFormat,
        response_parser: ResponseParser,
        messages: &NormalizedChatMessages,
    ) -> Option<ConversationMatch> {
        let settings = ConversationSettings {
            group_id,
            model,
            tools,
            model_chat_format,
            response_parser,
        };

        let mut best: Option<ConversationMatch> = None;

        for conversation in &self.conversations {
            if !conversation.has_settings(settings) {
                continue;
            }

            for node in &conversation.nodes {
                let Some(path) = conversation.path_indices_to_node(node.id) else {
                    continue;
                };
                if !conversation.path_is_resumable(&path) {
                    continue;
                }
                let conversation_messages = conversation.messages_for_path(&path);
                let prefix_len = conversation_messages.len();
                if prefix_len > messages.len() || !messages.starts_with(&conversation_messages) {
                    continue;
                }

                let tokens = conversation.tokens_for_path(&path);
                let processed_multimodal_data =
                    conversation.processed_multimodal_data_for_path(&path);
                if best
                    .as_ref()
                    .is_none_or(|matched| prefix_len > matched.prefix_len)
                {
                    best = Some(ConversationMatch {
                        id: node.id,
                        prefix_len,
                        tokens,
                        processed_multimodal_data,
                        needs_assistant_close: node.needs_assistant_close,
                    });
                }
            }
        }

        best
    }

    pub(crate) fn start_conversation(
        &mut self,
        metadata: ConversationMetadata,
        turn: CompletedConversationTurn,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let input_node_id = self.next_id;
        self.next_id += 1;
        let output_node_id = self.next_id;
        self.next_id += 1;
        let CompletedConversationTurn {
            input_messages,
            input_tokens,
            input_processed_multimodal_data,
            output_messages,
            output_tokens,
            logprobs,
            routed_experts,
            weight_version,
            output_resumable,
            output_needs_assistant_close,
            timestamp,
        } = turn;

        let mut conversation = Conversation {
            id,
            group_id: metadata.group_id,
            model: metadata.model,
            tools: metadata.tools,
            model_chat_format: metadata.model_chat_format,
            response_parser: metadata.response_parser,
            created_at: timestamp,
            updated_at: timestamp,
            roots: Vec::new(),
            nodes: Vec::new(),
        };
        conversation.push_node(ConversationNode {
            id: input_node_id,
            parent: None,
            segment: ConversationSegment::Input {
                messages: input_messages,
                tokens: input_tokens,
                processed_multimodal_data: input_processed_multimodal_data,
            },
            children: Vec::new(),
            routed_experts: None,
            weight_version: None,
            resumable: true,
            needs_assistant_close: false,
        });
        conversation.push_node(ConversationNode {
            id: output_node_id,
            parent: Some(input_node_id),
            segment: ConversationSegment::Output {
                messages: output_messages,
                tokens: output_tokens,
                logprobs,
            },
            children: Vec::new(),
            routed_experts,
            weight_version,
            resumable: output_resumable,
            needs_assistant_close: output_needs_assistant_close,
        });
        self.conversations.push(conversation);

        output_node_id
    }

    #[cfg(test)]
    pub(crate) fn append_turn(&mut self, node_id: u64, turn: CompletedConversationTurn) -> bool {
        self.append_turn_with_routed_experts_mode(node_id, turn, RoutedExpertsMode::Strict)
    }

    pub(crate) fn append_turn_with_routed_experts_mode(
        &mut self,
        node_id: u64,
        turn: CompletedConversationTurn,
        routed_experts_mode: RoutedExpertsMode,
    ) -> bool {
        let Some(conversation_index) = self
            .conversations
            .iter()
            .position(|conversation| conversation.contains_node(node_id))
        else {
            return false;
        };

        if !self.conversations[conversation_index].node_is_resumable(node_id) {
            return false;
        }

        let previous_routed_experts = self.conversations[conversation_index]
            .routed_experts_at(node_id)
            .expect("conversation contains node");

        if routed_experts_mode == RoutedExpertsMode::Strict
            && !routed_experts::incoming_extends_previous(
                previous_routed_experts.as_deref(),
                turn.routed_experts.as_deref(),
            )
        {
            return false;
        }

        let CompletedConversationTurn {
            input_messages,
            input_tokens,
            input_processed_multimodal_data,
            output_messages,
            output_tokens,
            logprobs,
            routed_experts,
            weight_version,
            output_resumable,
            output_needs_assistant_close,
            timestamp,
        } = turn;

        let output_parent_id = if input_messages.is_empty() && input_tokens.is_empty() {
            node_id
        } else {
            let input_node_id = self.next_id;
            self.next_id += 1;
            self.conversations[conversation_index].push_node(ConversationNode {
                id: input_node_id,
                parent: Some(node_id),
                segment: ConversationSegment::Input {
                    messages: input_messages,
                    tokens: input_tokens,
                    processed_multimodal_data: input_processed_multimodal_data,
                },
                children: Vec::new(),
                routed_experts: previous_routed_experts,
                weight_version: None,
                resumable: true,
                needs_assistant_close: false,
            });
            input_node_id
        };

        let output_node_id = self.next_id;
        self.next_id += 1;
        let conversation = &mut self.conversations[conversation_index];
        conversation.updated_at = timestamp;
        conversation.push_node(ConversationNode {
            id: output_node_id,
            parent: Some(output_parent_id),
            segment: ConversationSegment::Output {
                messages: output_messages,
                tokens: output_tokens,
                logprobs,
            },
            children: Vec::new(),
            routed_experts,
            weight_version,
            resumable: output_resumable,
            needs_assistant_close: output_needs_assistant_close,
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
        model_chat_format: ModelChatFormat,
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
                model_chat_format,
                response_parser: ResponseParser::default(),
            },
            CompletedConversationTurn {
                input_messages: input_messages.into(),
                input_tokens,
                input_processed_multimodal_data: Vec::new(),
                output_messages: output_messages.into(),
                output_tokens,
                logprobs,
                routed_experts: None,
                weight_version: None,
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp,
            },
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_completed_turn(
        &mut self,
        node_id: u64,
        input_messages: Vec<Value>,
        input_tokens: Vec<u32>,
        output_messages: Vec<Value>,
        output_tokens: Vec<u32>,
        logprobs: Vec<f64>,
        timestamp: u64,
    ) -> bool {
        self.append_turn(
            node_id,
            CompletedConversationTurn {
                input_messages: input_messages.into(),
                input_tokens,
                input_processed_multimodal_data: Vec::new(),
                output_messages: output_messages.into(),
                output_tokens,
                logprobs,
                routed_experts: None,
                weight_version: None,
                output_resumable: true,
                output_needs_assistant_close: false,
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

    fn messages(messages: Vec<Value>) -> NormalizedChatMessages {
        messages.into()
    }

    fn store_with_one_conversation() -> ConversationStore {
        let mut store = ConversationStore::default();
        store.start_completed_turn(
            "g".into(),
            "model-a".into(),
            None,
            ModelChatFormat::Qwen,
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
                    ModelChatFormat::Qwen,
                    ResponseParser::default(),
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
                ModelChatFormat::Qwen,
                ResponseParser::default(),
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
    fn exact_internal_input_match_branches_without_retokenizing() {
        let mut store = store_with_one_conversation();
        let first_output_id = store.conversations()[0].leaf_paths()[0].last().unwrap().id;
        assert!(store.append_completed_turn(
            first_output_id,
            vec![msg("user", "again")],
            vec![5, 6],
            vec![msg("assistant", "blue")],
            vec![7],
            vec![-0.7],
            11,
        ));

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
                ModelChatFormat::Qwen,
                ResponseParser::default(),
                &incoming,
            )
            .unwrap();

        assert_eq!(matched.prefix_len, 3);
        assert_eq!(matched.tokens, vec![1, 2, 3, 4, 5, 6]);

        assert!(store.append_completed_turn(
            matched.id,
            vec![],
            vec![],
            vec![msg("assistant", "yellow")],
            vec![8],
            vec![-0.8],
            12,
        ));

        let conversation = &store.conversations()[0];
        let paths: Vec<Vec<u32>> = conversation
            .leaf_paths()
            .into_iter()
            .map(|path| Conversation::tokens_for_nodes(&path))
            .collect();
        assert_eq!(
            paths,
            vec![vec![1, 2, 3, 4, 5, 6, 7], vec![1, 2, 3, 4, 5, 6, 8]]
        );
    }

    #[test]
    fn longest_prefix_wins() {
        let mut store = ConversationStore::default();
        store.start_completed_turn(
            "g".into(),
            "model-a".into(),
            None,
            ModelChatFormat::Qwen,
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
            ModelChatFormat::Qwen,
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
                ModelChatFormat::Qwen,
                ResponseParser::default(),
                &incoming,
            )
            .unwrap();

        assert_eq!(matched.prefix_len, 4);
        assert_eq!(matched.tokens, vec![1, 2, 3, 4]);
    }

    #[test]
    fn non_resumable_output_nodes_are_not_prefix_targets() {
        let mut store = ConversationStore::default();
        let output_id = store.start_conversation(
            ConversationMetadata {
                group_id: "g".into(),
                model: "model-a".into(),
                tools: None,
                model_chat_format: ModelChatFormat::Qwen,
                response_parser: ResponseParser::default(),
            },
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "hello")]),
                input_tokens: vec![1, 2],
                input_processed_multimodal_data: Vec::new(),
                output_messages: messages(vec![msg("assistant", "partial")]),
                output_tokens: vec![3],
                logprobs: vec![-0.3],
                routed_experts: None,
                weight_version: None,
                output_resumable: false,
                output_needs_assistant_close: false,
                timestamp: 10,
            },
        );
        let incoming = messages(vec![
            msg("user", "hello"),
            msg("assistant", "partial"),
            msg("user", "again"),
        ]);

        let matched = store
            .find_longest_prefix(
                "g",
                "model-a",
                None,
                ModelChatFormat::Qwen,
                ResponseParser::default(),
                &incoming,
            )
            .unwrap();

        assert_ne!(matched.id, output_id);
        assert_eq!(matched.prefix_len, 1);
        assert_eq!(matched.tokens, vec![1, 2]);
        assert!(!store.append_completed_turn(
            output_id,
            vec![msg("user", "again")],
            vec![4],
            vec![msg("assistant", "done")],
            vec![5],
            vec![-0.5],
            11,
        ));
    }

    #[test]
    fn interleaved_conversations_in_one_group_remain_separate() {
        let mut store = ConversationStore::default();
        let a_id = store.start_completed_turn(
            "g".into(),
            "model-a".into(),
            None,
            ModelChatFormat::Qwen,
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
            ModelChatFormat::Qwen,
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
        assert!(store.conversations()[0].contains_node(a_id));
        assert_eq!(
            store.conversations()[0].flattened_tokens(),
            vec![1, 2, 3, 4]
        );
        assert!(store.conversations()[1].contains_node(b_id));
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
            ModelChatFormat::Qwen,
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
                    ModelChatFormat::Qwen,
                    ResponseParser::default(),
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
                    ModelChatFormat::Qwen,
                    ResponseParser::default(),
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
                    ModelChatFormat::Qwen,
                    ResponseParser::default(),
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
                    ModelChatFormat::Qwen3,
                    ResponseParser::default(),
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
                model_chat_format: ModelChatFormat::Qwen,
                response_parser: ResponseParser::default(),
            },
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "hello")]),
                input_tokens: vec![1],
                input_processed_multimodal_data: Vec::new(),
                output_messages: messages(vec![msg("assistant", "hi")]),
                output_tokens: vec![2],
                logprobs: vec![-0.2],
                routed_experts: Some(vec![1, 2]),
                weight_version: None,
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp: 10,
            },
        );

        assert!(store.append_turn(
            id,
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "again")]),
                input_tokens: vec![3],
                input_processed_multimodal_data: Vec::new(),
                output_messages: messages(vec![msg("assistant", "done")]),
                output_tokens: vec![4],
                logprobs: vec![-0.4],
                routed_experts: Some(vec![1, 2, 3]),
                weight_version: None,
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp: 11,
            },
        ));

        let conversation = &store.conversations()[0];
        assert_eq!(
            conversation.leaf_paths()[0].last().unwrap().routed_experts,
            Some(vec![1, 2, 3])
        );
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
                model_chat_format: ModelChatFormat::Qwen,
                response_parser: ResponseParser::default(),
            },
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "hello")]),
                input_tokens: vec![1],
                input_processed_multimodal_data: Vec::new(),
                output_messages: messages(vec![msg("assistant", "hi")]),
                output_tokens: vec![2],
                logprobs: vec![-0.2],
                routed_experts: Some(vec![1, 2]),
                weight_version: None,
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp: 10,
            },
        );
        let before = store.conversations()[0].clone();

        assert!(!store.append_turn(
            id,
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "again")]),
                input_tokens: vec![3],
                input_processed_multimodal_data: Vec::new(),
                output_messages: messages(vec![msg("assistant", "done")]),
                output_tokens: vec![4],
                logprobs: vec![-0.4],
                routed_experts: Some(vec![9, 2, 3]),
                weight_version: None,
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp: 11,
            },
        ));

        assert_eq!(store.conversations()[0], before);
    }

    #[test]
    fn append_allows_divergent_routed_experts_in_latest_mode() {
        let mut store = ConversationStore::default();
        let id = store.start_conversation(
            ConversationMetadata {
                group_id: "g".into(),
                model: "model-a".into(),
                tools: None,
                model_chat_format: ModelChatFormat::Qwen,
                response_parser: ResponseParser::QwenPermissive,
            },
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "hello")]),
                input_tokens: vec![1],
                input_processed_multimodal_data: Vec::new(),
                output_messages: messages(vec![msg("assistant", "hi")]),
                output_tokens: vec![2],
                logprobs: vec![-0.2],
                routed_experts: Some(vec![1, 2]),
                weight_version: None,
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp: 10,
            },
        );

        assert!(store.append_turn_with_routed_experts_mode(
            id,
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "again")]),
                input_tokens: vec![3],
                input_processed_multimodal_data: Vec::new(),
                output_messages: messages(vec![msg("assistant", "done")]),
                output_tokens: vec![4],
                logprobs: vec![-0.4],
                routed_experts: Some(vec![9, 2, 3]),
                weight_version: None,
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp: 11,
            },
            RoutedExpertsMode::Latest,
        ));

        let conversation = &store.conversations()[0];
        assert_eq!(
            conversation.leaf_paths()[0].last().unwrap().routed_experts,
            Some(vec![9, 2, 3])
        );
        assert_eq!(conversation.flattened_tokens(), vec![1, 2, 3, 4]);
    }

    #[test]
    fn append_keeps_existing_behavior_when_routed_experts_are_missing() {
        let mut store = ConversationStore::default();
        let id = store.start_conversation(
            ConversationMetadata {
                group_id: "g".into(),
                model: "model-a".into(),
                tools: None,
                model_chat_format: ModelChatFormat::Qwen,
                response_parser: ResponseParser::default(),
            },
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "hello")]),
                input_tokens: vec![1],
                input_processed_multimodal_data: Vec::new(),
                output_messages: messages(vec![msg("assistant", "hi")]),
                output_tokens: vec![2],
                logprobs: vec![-0.2],
                routed_experts: Some(vec![1, 2]),
                weight_version: None,
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp: 10,
            },
        );

        assert!(store.append_turn(
            id,
            CompletedConversationTurn {
                input_messages: messages(vec![msg("user", "again")]),
                input_tokens: vec![3],
                input_processed_multimodal_data: Vec::new(),
                output_messages: messages(vec![msg("assistant", "done")]),
                output_tokens: vec![4],
                logprobs: vec![-0.4],
                routed_experts: None,
                weight_version: None,
                output_resumable: true,
                output_needs_assistant_close: false,
                timestamp: 11,
            },
        ));

        let conversation = &store.conversations()[0];
        assert_eq!(
            conversation.leaf_paths()[0].last().unwrap().routed_experts,
            None
        );
        assert_eq!(conversation.flattened_tokens(), vec![1, 2, 3, 4]);
    }

    #[test]
    fn delete_clears_group_conversations() {
        let mut store = ConversationStore::default();
        store.start_completed_turn(
            "g".into(),
            "model-a".into(),
            None,
            ModelChatFormat::Qwen,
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
            ModelChatFormat::Qwen,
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
