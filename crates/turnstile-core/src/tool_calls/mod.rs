use std::str::FromStr;

use async_openai::types::chat::{
    ChatCompletionMessageToolCalls, ChatCompletionToolChoiceOption, ChatCompletionTools,
    FinishReason, ToolChoiceOptions,
};
use serde::{Deserialize, Serialize};

use crate::normalized::{NormalizedChatMessages, NormalizedToolCall};

mod glm45;
mod qwen;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ModelChatFormat {
    Qwen,
    Qwen3,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseParser {
    #[default]
    QwenPermissive,
    QwenSglang,
    Glm45Sglang,
}

impl FromStr for ResponseParser {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "qwen_permissive" => Ok(Self::QwenPermissive),
            "qwen_sglang" => Ok(Self::QwenSglang),
            "glm45_sglang" => Ok(Self::Glm45Sglang),
            _ => Err(format!(
                "invalid response parser {value:?}; expected \"qwen_permissive\", \"qwen_sglang\", or \"glm45_sglang\""
            )),
        }
    }
}

pub(crate) struct ResponseParseContext<'a> {
    pub(crate) response_parser: ResponseParser,
    pub(crate) tools: Option<&'a [ChatCompletionTools]>,
    pub(crate) tool_choice: Option<&'a ChatCompletionToolChoiceOption>,
    pub(crate) history_tool_calls_count: usize,
    pub(crate) seeded: bool,
}

#[derive(Clone)]
pub(crate) struct ParsedOutput {
    pub(crate) messages: NormalizedChatMessages,
    pub(crate) finish_reason: FinishReason,
    pub(crate) force_empty_tool_calls: bool,
}

impl ParsedOutput {
    pub(crate) fn assistant_content(&self) -> Option<String> {
        self.messages
            .single_assistant()
            .and_then(|message| message.content_text())
    }

    pub(crate) fn assistant_tool_calls(&self) -> Option<Vec<ChatCompletionMessageToolCalls>> {
        self.messages
            .single_assistant()
            .and_then(|message| message.tool_calls_as_oai())
    }
}

pub(crate) fn parse_tool_calls(text: &str, context: ResponseParseContext<'_>) -> ParsedOutput {
    match context.response_parser {
        ResponseParser::QwenPermissive => qwen::parse_permissive(text, context),
        ResponseParser::QwenSglang | ResponseParser::Glm45Sglang => sglang_parse(text, context),
    }
}

/// Shared entrypoint for the SGLang-parity parsers (`qwen_sglang`, `glm45_sglang`).
///
/// SGLang only attempts tool parsing when tools are declared and `tool_choice`
/// isn't `none`. Apply that precondition once here so the individual parsers
/// deal only with model-specific syntax, then dispatch to the matching parser.
fn sglang_parse(text: &str, context: ResponseParseContext<'_>) -> ParsedOutput {
    if !sglang_should_parse_tools(context.tools, context.tool_choice) {
        return assistant_text(text);
    }
    match context.response_parser {
        ResponseParser::QwenSglang => qwen::parse_sglang(text, context),
        ResponseParser::Glm45Sglang => glm45::parse_sglang(text, context),
        ResponseParser::QwenPermissive => {
            unreachable!("qwen_permissive is not dispatched through sglang_parse")
        }
    }
}

fn assistant_text(text: &str) -> ParsedOutput {
    ParsedOutput {
        messages: NormalizedChatMessages::from_assistant_output(Some(text.to_string()), Vec::new()),
        finish_reason: FinishReason::Stop,
        force_empty_tool_calls: false,
    }
}

fn tool_call_id(counter: &mut Option<u32>) -> String {
    match counter {
        Some(i) => {
            let id = format!("call_{i:032x}");
            *i += 1;
            id
        }
        None => format!("call_{}", uuid::Uuid::new_v4().simple()),
    }
}

fn sglang_should_parse_tools(
    tools: Option<&[ChatCompletionTools]>,
    tool_choice: Option<&ChatCompletionToolChoiceOption>,
) -> bool {
    if tools.is_none_or(|tools| tools.is_empty()) {
        return false;
    }
    !matches!(
        tool_choice,
        Some(ChatCompletionToolChoiceOption::Mode(
            ToolChoiceOptions::None
        ))
    )
}

fn sglang_tool_choice_uses_json_array(
    tool_choice: Option<&ChatCompletionToolChoiceOption>,
) -> bool {
    matches!(
        tool_choice,
        Some(ChatCompletionToolChoiceOption::Mode(
            ToolChoiceOptions::Required
        )) | Some(ChatCompletionToolChoiceOption::Function(_))
    )
}

fn parse_sglang_json_array_tool_calls(
    text: &str,
    context: ResponseParseContext<'_>,
) -> ParsedOutput {
    let mut counter = if context.seeded {
        Some(context.history_tool_calls_count as u32)
    } else {
        None
    };
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(text) else {
        return ParsedOutput {
            messages: NormalizedChatMessages::from_assistant_output(
                Some(text.to_string()),
                Vec::new(),
            ),
            finish_reason: FinishReason::ToolCalls,
            force_empty_tool_calls: true,
        };
    };
    let Some(items) = parsed.as_array() else {
        return ParsedOutput {
            messages: NormalizedChatMessages::from_assistant_output(
                Some(text.to_string()),
                Vec::new(),
            ),
            finish_reason: FinishReason::ToolCalls,
            force_empty_tool_calls: true,
        };
    };

    let mut tool_calls = Vec::new();
    for item in items {
        let Some(name) = item.get("name").and_then(|value| value.as_str()) else {
            continue;
        };
        let Some(parameters) = item.get("parameters") else {
            continue;
        };
        tool_calls.push(NormalizedToolCall::function(
            tool_call_id(&mut counter),
            name.to_string(),
            parameters.to_string(),
        ));
    }

    let force_empty_tool_calls = tool_calls.is_empty();
    ParsedOutput {
        messages: NormalizedChatMessages::from_assistant_output(None, tool_calls),
        finish_reason: FinishReason::ToolCalls,
        force_empty_tool_calls,
    }
}

fn sglang_tool_calls_from_json(
    parsed: &serde_json::Value,
    tools: Option<&[ChatCompletionTools]>,
    counter: &mut Option<u32>,
) -> Vec<NormalizedToolCall> {
    let calls = parsed.as_array().map_or_else(
        || vec![parsed],
        |items| items.iter().collect::<Vec<&serde_json::Value>>(),
    );
    let mut tool_calls = Vec::new();
    for call in calls {
        let Some(name) = call.get("name").and_then(|value| value.as_str()) else {
            continue;
        };
        if !sglang_tool_exists(name, tools) {
            continue;
        }
        let arguments = call
            .get("parameters")
            .or_else(|| call.get("arguments"))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}))
            .to_string();
        tool_calls.push(NormalizedToolCall::function(
            tool_call_id(counter),
            name.to_string(),
            arguments,
        ));
    }
    tool_calls
}

fn sglang_tool_exists(name: &str, tools: Option<&[ChatCompletionTools]>) -> bool {
    tools.is_some_and(|tools| {
        tools.iter().any(|tool| match tool {
            ChatCompletionTools::Function(function) => function.function.name == name,
            ChatCompletionTools::Custom(custom) => custom.custom.name == name,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[test]
    fn response_parser_defaults_and_deserializes() {
        #[derive(Default, Deserialize)]
        #[serde(default)]
        struct Settings {
            response_parser: ResponseParser,
        }

        let default_settings: Settings = serde_json::from_str("{}").unwrap();
        assert_eq!(
            default_settings.response_parser,
            ResponseParser::QwenPermissive
        );

        let sglang_settings: Settings =
            serde_json::from_str(r#"{"response_parser":"qwen_sglang"}"#).unwrap();
        assert_eq!(sglang_settings.response_parser, ResponseParser::QwenSglang);

        let glm45_settings: Settings =
            serde_json::from_str(r#"{"response_parser":"glm45_sglang"}"#).unwrap();
        assert_eq!(glm45_settings.response_parser, ResponseParser::Glm45Sglang);

        let invalid = serde_json::from_str::<Settings>(r#"{"response_parser":"strict"}"#);
        assert!(invalid.is_err());
    }
}
