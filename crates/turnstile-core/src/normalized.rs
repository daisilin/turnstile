use async_openai::types::chat::{
    ChatCompletionMessageCustomToolCall, ChatCompletionMessageToolCall,
    ChatCompletionMessageToolCalls, ChatCompletionRequestAssistantMessageContent,
    ChatCompletionRequestAssistantMessageContentPart, ChatCompletionRequestDeveloperMessageContent,
    ChatCompletionRequestDeveloperMessageContentPart, ChatCompletionRequestMessage,
    ChatCompletionRequestSystemMessageContent, ChatCompletionRequestSystemMessageContentPart,
    ChatCompletionRequestToolMessageContent, ChatCompletionRequestToolMessageContentPart,
    ChatCompletionRequestUserMessageContent, ChatCompletionRequestUserMessageContentPart,
    CustomTool, FunctionCall,
};
use serde_json::{Value, json};
use std::sync::Arc;

use crate::image_store::{ImageRef, ImageStore};

/// Model-independent chat messages used for conversation identity.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct NormalizedChatMessages(pub(crate) Vec<NormalizedChatMessage>);

impl NormalizedChatMessages {
    pub(crate) fn as_slice(&self) -> &[NormalizedChatMessage] {
        &self.0
    }

    pub(crate) fn from_oai(messages: Vec<ChatCompletionRequestMessage>) -> Result<Self, String> {
        messages
            .into_iter()
            .map(NormalizedChatMessage::from_oai)
            .collect::<Result<Vec<_>, _>>()
            .map(Self)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn from_oai_for_group(
        messages: Vec<ChatCompletionRequestMessage>,
        image_store: &Arc<ImageStore>,
        group_id: &str,
    ) -> Result<Self, String> {
        messages
            .into_iter()
            .map(|message| {
                NormalizedChatMessage::from_oai_for_group(message, image_store, group_id)
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Self)
    }

    pub(crate) fn from_assistant_output(
        content: Option<String>,
        tool_calls: Vec<NormalizedToolCall>,
    ) -> Self {
        Self(vec![NormalizedChatMessage {
            role: NormalizedRole::Assistant,
            name: None,
            content: content.map(text_content).unwrap_or_default(),
            tool_calls,
            tool_call_id: None,
            function_call: None,
            refusal: None,
        }])
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn starts_with(&self, prefix: &Self) -> bool {
        self.len() >= prefix.len()
            && self
                .0
                .iter()
                .zip(prefix.as_slice())
                .all(|(incoming, stored)| incoming.matches_replay_prefix(stored))
    }

    pub(crate) fn suffix_from(&self, prefix_len: usize) -> Self {
        Self(self.0[prefix_len..].to_vec())
    }

    pub(crate) fn single_assistant(&self) -> Option<&NormalizedChatMessage> {
        match self.as_slice() {
            [message] if message.role == NormalizedRole::Assistant => Some(message),
            _ => None,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn image_refs(&self) -> Vec<ImageRef> {
        let mut out = Vec::new();
        for message in &self.0 {
            for part in &message.content {
                if let NormalizedContentPart::Image(image_ref) = part {
                    out.push(*image_ref);
                }
            }
        }
        out
    }

    pub(crate) fn contains_images(&self) -> bool {
        self.0.iter().any(|message| {
            message
                .content
                .iter()
                .any(|part| matches!(part, NormalizedContentPart::Image(_)))
        })
    }

    pub(crate) fn to_model_input_values(&self) -> Vec<Value> {
        self.0
            .iter()
            .map(NormalizedChatMessage::to_model_input_value)
            .collect()
    }
}

#[cfg(test)]
impl From<Vec<Value>> for NormalizedChatMessages {
    fn from(messages: Vec<Value>) -> Self {
        let messages =
            serde_json::from_value::<Vec<ChatCompletionRequestMessage>>(Value::Array(messages))
                .expect("normalized message test fixture should use OpenAI chat message shape");
        Self::from_oai(messages).expect("test fixture should normalize")
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum NormalizedRole {
    Developer,
    System,
    User,
    Assistant,
    Tool,
    Function,
}

impl NormalizedRole {
    fn as_str(self) -> &'static str {
        match self {
            Self::Developer => "developer",
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
            Self::Function => "function",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NormalizedChatMessage {
    pub(crate) role: NormalizedRole,
    name: Option<String>,
    content: Vec<NormalizedContentPart>,
    tool_calls: Vec<NormalizedToolCall>,
    tool_call_id: Option<String>,
    function_call: Option<NormalizedFunctionCall>,
    refusal: Option<String>,
}

impl NormalizedChatMessage {
    #[allow(deprecated)]
    fn from_oai(message: ChatCompletionRequestMessage) -> Result<Self, String> {
        match message {
            ChatCompletionRequestMessage::Developer(message) => Ok(Self {
                role: NormalizedRole::Developer,
                name: message.name,
                content: normalize_developer_content(message.content)?,
                tool_calls: Vec::new(),
                tool_call_id: None,
                function_call: None,
                refusal: None,
            }),
            ChatCompletionRequestMessage::System(message) => Ok(Self {
                role: NormalizedRole::System,
                name: message.name,
                content: normalize_system_content(message.content)?,
                tool_calls: Vec::new(),
                tool_call_id: None,
                function_call: None,
                refusal: None,
            }),
            ChatCompletionRequestMessage::User(message) => Ok(Self {
                role: NormalizedRole::User,
                name: message.name,
                content: normalize_user_content(message.content)?,
                tool_calls: Vec::new(),
                tool_call_id: None,
                function_call: None,
                refusal: None,
            }),
            ChatCompletionRequestMessage::Assistant(message) => Ok(Self {
                role: NormalizedRole::Assistant,
                name: message.name,
                content: message
                    .content
                    .map(normalize_assistant_content)
                    .transpose()?
                    .unwrap_or_default(),
                tool_calls: message
                    .tool_calls
                    .unwrap_or_default()
                    .into_iter()
                    .map(NormalizedToolCall::from_oai)
                    .collect(),
                tool_call_id: None,
                function_call: message.function_call.map(NormalizedFunctionCall::from),
                refusal: message.refusal,
            }),
            ChatCompletionRequestMessage::Tool(message) => Ok(Self {
                role: NormalizedRole::Tool,
                name: None,
                content: normalize_tool_content(message.content)?,
                tool_calls: Vec::new(),
                tool_call_id: Some(message.tool_call_id),
                function_call: None,
                refusal: None,
            }),
            ChatCompletionRequestMessage::Function(message) => Ok(Self {
                role: NormalizedRole::Function,
                name: Some(message.name),
                content: message.content.map(text_content).unwrap_or_default(),
                tool_calls: Vec::new(),
                tool_call_id: None,
                function_call: None,
                refusal: None,
            }),
        }
    }

    #[allow(deprecated)]
    #[cfg_attr(not(test), allow(dead_code))]
    fn from_oai_for_group(
        message: ChatCompletionRequestMessage,
        image_store: &Arc<ImageStore>,
        group_id: &str,
    ) -> Result<Self, String> {
        match message {
            ChatCompletionRequestMessage::User(message) => Ok(Self {
                role: NormalizedRole::User,
                name: message.name,
                content: normalize_user_content_for_group(message.content, image_store, group_id)?,
                tool_calls: Vec::new(),
                tool_call_id: None,
                function_call: None,
                refusal: None,
            }),
            other => Self::from_oai(other),
        }
    }

    pub(crate) fn content_text(&self) -> Option<String> {
        if self.content.is_empty() {
            return None;
        }
        Some(
            self.content
                .iter()
                .map(|part| match part {
                    NormalizedContentPart::Text(text) => text.as_str(),
                    NormalizedContentPart::Image(_) => "",
                })
                .collect::<String>(),
        )
    }

    pub(crate) fn tool_calls_as_oai(&self) -> Option<Vec<ChatCompletionMessageToolCalls>> {
        if self.tool_calls.is_empty() {
            return None;
        }
        Some(
            self.tool_calls
                .iter()
                .map(NormalizedToolCall::to_oai)
                .collect(),
        )
    }

    fn matches_replay_prefix(&self, stored: &Self) -> bool {
        if self.role != stored.role || self.name != stored.name || self.refusal != stored.refusal {
            return false;
        }

        if self.role == NormalizedRole::Assistant
            && !self.content.is_empty()
            && self.content == stored.content
        {
            return true;
        }

        self == stored
    }

    fn to_model_input_value(&self) -> Value {
        let mut object = serde_json::Map::new();
        object.insert(
            "role".to_string(),
            Value::String(self.role.as_str().to_string()),
        );
        if let Some(name) = &self.name {
            object.insert("name".to_string(), Value::String(name.clone()));
        }
        match self.role {
            NormalizedRole::Assistant if self.content.is_empty() => {
                object.insert("content".to_string(), Value::Null);
            }
            NormalizedRole::Function if self.content.is_empty() => {
                object.insert("content".to_string(), Value::Null);
            }
            _ => {
                object.insert("content".to_string(), self.content_as_parts_value());
            }
        }
        if !self.tool_calls.is_empty() {
            object.insert(
                "tool_calls".to_string(),
                Value::Array(
                    self.tool_calls
                        .iter()
                        .map(NormalizedToolCall::to_model_input_value)
                        .collect(),
                ),
            );
        }
        if let Some(tool_call_id) = &self.tool_call_id {
            object.insert(
                "tool_call_id".to_string(),
                Value::String(tool_call_id.clone()),
            );
        }
        if let Some(function_call) = &self.function_call {
            object.insert(
                "function_call".to_string(),
                json!({
                    "name": function_call.name,
                    "arguments": function_call.arguments,
                }),
            );
        }
        if let Some(refusal) = &self.refusal {
            object.insert("refusal".to_string(), Value::String(refusal.clone()));
        }
        Value::Object(object)
    }

    fn content_as_parts_value(&self) -> Value {
        Value::Array(
            self.content
                .iter()
                .map(|part| match part {
                    NormalizedContentPart::Text(text) => {
                        json!({"type": "text", "text": text})
                    }
                    NormalizedContentPart::Image(image_ref) => json!({
                        "type": "image_url",
                        "image_url": {
                            "url": format!("turnstile:image_ref:{}", image_ref.to_hex()),
                        },
                    }),
                })
                .collect(),
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum NormalizedContentPart {
    Text(String),
    Image(ImageRef),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NormalizedToolCall {
    id: String,
    kind: NormalizedToolCallKind,
}

impl NormalizedToolCall {
    pub(crate) fn function(id: String, name: String, arguments: String) -> Self {
        Self {
            id,
            kind: NormalizedToolCallKind::Function(NormalizedFunctionCall { name, arguments }),
        }
    }

    fn from_oai(tool_call: ChatCompletionMessageToolCalls) -> Self {
        match tool_call {
            ChatCompletionMessageToolCalls::Function(call) => {
                Self::function(call.id, call.function.name, call.function.arguments)
            }
            ChatCompletionMessageToolCalls::Custom(call) => Self {
                id: call.id,
                kind: NormalizedToolCallKind::Custom {
                    name: call.custom_tool.name,
                    input: call.custom_tool.input,
                },
            },
        }
    }

    fn to_oai(&self) -> ChatCompletionMessageToolCalls {
        match &self.kind {
            NormalizedToolCallKind::Function(function) => {
                ChatCompletionMessageToolCalls::Function(ChatCompletionMessageToolCall {
                    id: self.id.clone(),
                    function: FunctionCall {
                        name: function.name.clone(),
                        arguments: function.arguments.clone(),
                    },
                })
            }
            NormalizedToolCallKind::Custom { name, input } => {
                ChatCompletionMessageToolCalls::Custom(ChatCompletionMessageCustomToolCall {
                    id: self.id.clone(),
                    custom_tool: CustomTool {
                        name: name.clone(),
                        input: input.clone(),
                    },
                })
            }
        }
    }

    fn to_model_input_value(&self) -> Value {
        match &self.kind {
            NormalizedToolCallKind::Function(function) => json!({
                "type": "function",
                "id": self.id,
                "function": {
                    "name": function.name,
                    "arguments": function.arguments,
                },
            }),
            NormalizedToolCallKind::Custom { name, input } => json!({
                "type": "custom",
                "id": self.id,
                "custom_tool": {
                    "name": name,
                    "input": input,
                },
            }),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum NormalizedToolCallKind {
    Function(NormalizedFunctionCall),
    Custom { name: String, input: String },
}

#[derive(Clone, Debug, PartialEq)]
struct NormalizedFunctionCall {
    name: String,
    arguments: String,
}

impl From<FunctionCall> for NormalizedFunctionCall {
    fn from(function: FunctionCall) -> Self {
        Self {
            name: function.name,
            arguments: function.arguments,
        }
    }
}

fn text_content(text: String) -> Vec<NormalizedContentPart> {
    vec![NormalizedContentPart::Text(text)]
}

fn push_text_part(parts: &mut Vec<NormalizedContentPart>, text: String) {
    if let Some(NormalizedContentPart::Text(previous)) = parts.last_mut() {
        previous.push_str(&text);
    } else {
        parts.push(NormalizedContentPart::Text(text));
    }
}

fn normalize_developer_content(
    content: ChatCompletionRequestDeveloperMessageContent,
) -> Result<Vec<NormalizedContentPart>, String> {
    match content {
        ChatCompletionRequestDeveloperMessageContent::Text(text) => Ok(text_content(text)),
        ChatCompletionRequestDeveloperMessageContent::Array(parts) => {
            let mut normalized = Vec::new();
            for part in parts {
                match part {
                    ChatCompletionRequestDeveloperMessageContentPart::Text(text) => {
                        push_text_part(&mut normalized, text.text)
                    }
                }
            }
            Ok(normalized)
        }
    }
}

fn normalize_system_content(
    content: ChatCompletionRequestSystemMessageContent,
) -> Result<Vec<NormalizedContentPart>, String> {
    match content {
        ChatCompletionRequestSystemMessageContent::Text(text) => Ok(text_content(text)),
        ChatCompletionRequestSystemMessageContent::Array(parts) => {
            let mut normalized = Vec::new();
            for part in parts {
                match part {
                    ChatCompletionRequestSystemMessageContentPart::Text(text) => {
                        push_text_part(&mut normalized, text.text)
                    }
                }
            }
            Ok(normalized)
        }
    }
}

fn normalize_user_content(
    content: ChatCompletionRequestUserMessageContent,
) -> Result<Vec<NormalizedContentPart>, String> {
    match content {
        ChatCompletionRequestUserMessageContent::Text(text) => Ok(text_content(text)),
        ChatCompletionRequestUserMessageContent::Array(parts) => {
            let mut normalized = Vec::new();
            for part in parts {
                match part {
                    ChatCompletionRequestUserMessageContentPart::Text(text) => {
                        push_text_part(&mut normalized, text.text)
                    }
                    ChatCompletionRequestUserMessageContentPart::ImageUrl(_) => {
                        return Err("image_url content parts are not supported".to_string());
                    }
                    ChatCompletionRequestUserMessageContentPart::InputAudio(_) => {
                        return Err("input_audio content parts are not supported".to_string());
                    }
                    ChatCompletionRequestUserMessageContentPart::File(_) => {
                        return Err("file content parts are not supported".to_string());
                    }
                }
            }
            Ok(normalized)
        }
    }
}

fn normalize_user_content_for_group(
    content: ChatCompletionRequestUserMessageContent,
    image_store: &Arc<ImageStore>,
    group_id: &str,
) -> Result<Vec<NormalizedContentPart>, String> {
    match content {
        ChatCompletionRequestUserMessageContent::Text(text) => Ok(text_content(text)),
        ChatCompletionRequestUserMessageContent::Array(parts) => {
            let mut normalized = Vec::new();
            for part in parts {
                match part {
                    ChatCompletionRequestUserMessageContentPart::Text(text) => {
                        push_text_part(&mut normalized, text.text)
                    }
                    ChatCompletionRequestUserMessageContentPart::ImageUrl(image) => {
                        let bytes = decode_image_url(&image.image_url.url)?;
                        normalized.push(NormalizedContentPart::Image(
                            image_store.put_for_group(group_id, bytes),
                        ));
                    }
                    ChatCompletionRequestUserMessageContentPart::InputAudio(_) => {
                        return Err("input_audio content parts are not supported".to_string());
                    }
                    ChatCompletionRequestUserMessageContentPart::File(_) => {
                        return Err("file content parts are not supported".to_string());
                    }
                }
            }
            Ok(normalized)
        }
    }
}

/// Pull base64-encoded bytes out of a `data:image/...;base64,...` data URL.
/// Plain `http(s)://` URLs are rejected because Turnstile cannot fetch them
/// during request handling.
fn decode_image_url(url: &str) -> Result<Vec<u8>, String> {
    let Some(stripped) = url.strip_prefix("data:") else {
        return Err(format!(
            "image_url must be a data:... URL with inline base64 bytes, got {}",
            redacted_image_url(url)
        ));
    };
    let Some((_mime_part, b64)) = stripped.split_once(";base64,") else {
        return Err(format!(
            "image data URL must use ;base64,<...> encoding, got {}",
            redacted_image_url(url)
        ));
    };
    use base64::Engine;
    base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| format!("image base64 decode failed: {e}"))
}

fn redacted_image_url(url: &str) -> String {
    if url.len() <= 64 {
        url.to_string()
    } else {
        format!("{}... (len={})", &url[..64], url.len())
    }
}

fn normalize_assistant_content(
    content: ChatCompletionRequestAssistantMessageContent,
) -> Result<Vec<NormalizedContentPart>, String> {
    match content {
        ChatCompletionRequestAssistantMessageContent::Text(text) => Ok(text_content(text)),
        ChatCompletionRequestAssistantMessageContent::Array(parts) => {
            let mut normalized = Vec::new();
            for part in parts {
                match part {
                    ChatCompletionRequestAssistantMessageContentPart::Text(text) => {
                        push_text_part(&mut normalized, text.text)
                    }
                    ChatCompletionRequestAssistantMessageContentPart::Refusal(_) => {
                        return Err("assistant refusal content parts are not supported".to_string());
                    }
                }
            }
            Ok(normalized)
        }
    }
}

fn normalize_tool_content(
    content: ChatCompletionRequestToolMessageContent,
) -> Result<Vec<NormalizedContentPart>, String> {
    match content {
        ChatCompletionRequestToolMessageContent::Text(text) => Ok(text_content(text)),
        ChatCompletionRequestToolMessageContent::Array(parts) => {
            let mut normalized = Vec::new();
            for part in parts {
                match part {
                    ChatCompletionRequestToolMessageContentPart::Text(text) => {
                        push_text_part(&mut normalized, text.text)
                    }
                }
            }
            Ok(normalized)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::image_store::ImageStore;

    fn messages(messages: Vec<Value>) -> NormalizedChatMessages {
        NormalizedChatMessages::from(messages)
    }

    fn data_url(bytes: &[u8]) -> String {
        use base64::Engine;
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(bytes)
        )
    }

    #[test]
    fn flat_text_and_text_part_arrays_normalize_the_same() {
        let flat = messages(vec![json!({"role": "user", "content": "hello"})]);
        let array = messages(vec![json!({
            "role": "user",
            "content": [{"type": "text", "text": "hello"}]
        })]);

        assert_eq!(flat, array);
    }

    #[test]
    fn adjacent_text_parts_are_coalesced() {
        let split = messages(vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "hel"},
                {"type": "text", "text": "lo"}
            ]
        })]);
        let flat = messages(vec![json!({"role": "user", "content": "hello"})]);

        assert_eq!(split, flat);
    }

    #[test]
    fn user_image_parts_are_stored_as_image_refs() {
        let image_store = Arc::new(ImageStore::default());
        let normalized = NormalizedChatMessages::from_oai_for_group(
            vec![
                serde_json::from_value(json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look"},
                        {"type": "image_url", "image_url": {"url": data_url(b"img")}}
                    ]
                }))
                .unwrap(),
            ],
            &image_store,
            "group-a",
        )
        .unwrap();

        let refs = normalized.image_refs();
        assert_eq!(refs.len(), 1);
        assert_eq!(image_store.get(&refs[0]).as_deref(), Some(&b"img"[..]));
    }

    #[test]
    fn duplicate_image_bytes_share_one_store_entry_but_preserve_occurrences() {
        let image_store = Arc::new(ImageStore::default());
        let normalized = NormalizedChatMessages::from_oai_for_group(
            vec![
                serde_json::from_value(json!({
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url(b"same")}},
                        {"type": "image_url", "image_url": {"url": data_url(b"same")}}
                    ]
                }))
                .unwrap(),
            ],
            &image_store,
            "group-a",
        )
        .unwrap();

        let refs = normalized.image_refs();
        assert_eq!(refs.len(), 2);
        assert_eq!(refs[0], refs[1]);
        assert_eq!(image_store.len(), 1);
    }

    #[test]
    fn image_refs_are_released_by_group() {
        let image_store = Arc::new(ImageStore::default());
        let normalized = NormalizedChatMessages::from_oai_for_group(
            vec![
                serde_json::from_value(json!({
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url(b"img")}}
                    ]
                }))
                .unwrap(),
            ],
            &image_store,
            "group-a",
        )
        .unwrap();

        let image_ref = normalized.image_refs()[0];
        assert!(image_store.get(&image_ref).is_some());
        image_store.release_group("group-a");
        assert!(image_store.get(&image_ref).is_none());
    }

    #[test]
    fn tool_call_argument_strings_are_preserved_in_normalized_identity() {
        let compact = messages(vec![json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "type": "function",
                "id": "call_1",
                "function": {
                    "name": "bash",
                    "arguments": "{\"command\":\"ls\"}"
                }
            }]
        })]);
        let spaced = messages(vec![json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "type": "function",
                "id": "call_1",
                "function": {
                    "name": "bash",
                    "arguments": "{\"command\": \"ls\"}"
                }
            }]
        })]);

        assert_ne!(compact, spaced);
    }

    #[test]
    fn tool_call_ids_are_part_of_normalized_identity() {
        let first = messages(vec![json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "type": "function",
                "id": "call_1",
                "function": {
                    "name": "bash",
                    "arguments": "{}"
                }
            }]
        })]);
        let second = messages(vec![json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "type": "function",
                "id": "call_2",
                "function": {
                    "name": "bash",
                    "arguments": "{}"
                }
            }]
        })]);

        assert_ne!(first, second);
    }

    #[test]
    fn assistant_replay_prefix_matches_on_generated_content() {
        let stored = messages(vec![json!({
            "role": "assistant",
            "content": "<tool_call>\n{\"name\":\"bash\",\"arguments\":{\"command\":\"ls\"}}\n</tool_call>",
            "tool_calls": [{
                "type": "function",
                "id": "call_1",
                "function": {
                    "name": "bash",
                    "arguments": "{\"command\":\"ls\"}"
                }
            }]
        })]);
        let incoming = messages(vec![json!({
            "role": "assistant",
            "content": "<tool_call>\n{\"name\":\"bash\",\"arguments\":{\"command\":\"ls\"}}\n</tool_call>",
            "tool_calls": [{
                "type": "function",
                "id": "call_2",
                "function": {
                    "name": "bash",
                    "arguments": "{\"command\": \"ls\"}"
                }
            }]
        })]);

        assert_ne!(incoming, stored);
        assert!(incoming.starts_with(&stored));
    }
}
