use std::str::FromStr;

use async_openai::types::chat::{
    ChatCompletionMessageToolCalls, ChatCompletionToolChoiceOption, ChatCompletionTools,
    FinishReason, ToolChoiceOptions,
};
use serde::{Deserialize, Serialize};

use crate::normalized::{NormalizedChatMessages, NormalizedToolCall};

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
}

impl FromStr for ResponseParser {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "qwen_permissive" => Ok(Self::QwenPermissive),
            "qwen_sglang" => Ok(Self::QwenSglang),
            _ => Err(format!(
                "invalid response parser {value:?}; expected \"qwen_permissive\" or \"qwen_sglang\""
            )),
        }
    }
}

pub(crate) struct ResponseParseContext<'a> {
    pub(crate) response_parser: ResponseParser,
    pub(crate) model_chat_format: ModelChatFormat,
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

pub(crate) fn parse_tool_calls(text: &str, context: ResponseParseContext<'_>) -> ParsedOutput {
    match context.response_parser {
        ResponseParser::QwenPermissive => match context.model_chat_format {
            ModelChatFormat::Qwen | ModelChatFormat::Qwen3 => {
                parse_qwen_permissive_tool_calls(text, context.seeded)
            }
        },
        ResponseParser::QwenSglang => match context.model_chat_format {
            ModelChatFormat::Qwen | ModelChatFormat::Qwen3 => {
                parse_qwen_sglang_tool_calls(text, context)
            }
        },
    }
}

fn strip_qwen_thinking(text: &str) -> String {
    const START: &str = "<think>";
    const END: &str = "</think>";

    let mut stripped = String::new();
    let mut rest = text;
    loop {
        let start = rest.find(START);
        let end = rest.find(END);

        match (start, end) {
            (None, None) => {
                stripped.push_str(rest);
                return stripped;
            }
            (None, Some(end)) => {
                rest = &rest[end + END.len()..];
            }
            (Some(start), Some(end)) if end < start => {
                rest = &rest[end + END.len()..];
            }
            (Some(start), _) => {
                stripped.push_str(&rest[..start]);

                let after_start = start + START.len();
                let Some(end) = rest[after_start..].find(END) else {
                    return stripped;
                };
                let after_end = after_start + end + END.len();
                rest = &rest[after_end..];
            }
        };
    }
}

fn parse_qwen_permissive_tool_calls(text: &str, seeded: bool) -> ParsedOutput {
    let mut counter = if seeded { Some(0u32) } else { None };
    let mut tool_calls: Vec<NormalizedToolCall> = Vec::new();
    let content = strip_qwen_thinking(text);
    let mut search_from = 0;

    while let Some(start) = content[search_from..].find("<tool_call>") {
        let abs_start = search_from + start;
        let after_tag = abs_start + "<tool_call>".len();
        if let Some(end) = content[after_tag..].find("</tool_call>") {
            let abs_end = after_tag + end;
            let body = content[after_tag..abs_end].trim();
            let id = tool_call_id(&mut counter);

            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(body) {
                let name = parsed
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let arguments = parsed
                    .get("arguments")
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "{}".to_string());
                tool_calls.push(NormalizedToolCall::function(id, name, arguments));
            } else {
                tool_calls.push(NormalizedToolCall::function(
                    id,
                    "parse_failure".to_string(),
                    body.to_string(),
                ));
            }
            search_from = abs_end + "</tool_call>".len();
        } else {
            search_from = content.len();
        }
    }

    if tool_calls.is_empty() {
        ParsedOutput {
            messages: NormalizedChatMessages::from_assistant_output(Some(content), Vec::new()),
            finish_reason: FinishReason::Stop,
            force_empty_tool_calls: false,
        }
    } else {
        ParsedOutput {
            messages: NormalizedChatMessages::from_assistant_output(Some(content), tool_calls),
            finish_reason: FinishReason::ToolCalls,
            force_empty_tool_calls: false,
        }
    }
}

fn parse_qwen_sglang_tool_calls(text: &str, context: ResponseParseContext<'_>) -> ParsedOutput {
    const BOT_TOKEN: &str = "<tool_call>\n";
    const EOT_TOKEN: &str = "\n</tool_call>";

    if !sglang_should_parse_tools(context.tools, context.tool_choice) {
        return assistant_text(text);
    }

    if sglang_tool_choice_uses_json_array(context.tool_choice) {
        return parse_qwen_sglang_json_array_tool_calls(text, context);
    }

    if !text.contains(BOT_TOKEN) {
        return assistant_text(text);
    }

    let normal_text = text
        .find(BOT_TOKEN)
        .map(|idx| text[..idx].trim().to_string())
        .unwrap_or_else(|| text.to_string());

    let mut counter = if context.seeded {
        Some(context.history_tool_calls_count as u32)
    } else {
        None
    };
    let mut tool_calls = Vec::new();
    let mut search_from = 0;
    while let Some(start) = text[search_from..].find(BOT_TOKEN) {
        let body_start = search_from + start + BOT_TOKEN.len();
        let Some(end) = text[body_start..].find(EOT_TOKEN) else {
            break;
        };
        let body_end = body_start + end;
        let body = text[body_start..body_end].trim();
        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(body) {
            tool_calls.extend(sglang_tool_calls_from_json(
                &parsed,
                context.tools,
                &mut counter,
            ));
        }
        search_from = body_end + EOT_TOKEN.len();
    }

    if tool_calls.is_empty() {
        ParsedOutput {
            messages: NormalizedChatMessages::from_assistant_output(
                Some(text.to_string()),
                Vec::new(),
            ),
            finish_reason: FinishReason::ToolCalls,
            force_empty_tool_calls: true,
        }
    } else {
        ParsedOutput {
            messages: NormalizedChatMessages::from_assistant_output(
                if normal_text.is_empty() {
                    None
                } else {
                    Some(normal_text)
                },
                tool_calls,
            ),
            finish_reason: FinishReason::ToolCalls,
            force_empty_tool_calls: false,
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

fn parse_qwen_sglang_json_array_tool_calls(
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

    fn parse_permissive(text: &str, seeded: bool) -> ParsedOutput {
        parse_tool_calls(
            text,
            ResponseParseContext {
                response_parser: ResponseParser::QwenPermissive,
                model_chat_format: ModelChatFormat::Qwen,
                tools: None,
                tool_choice: None,
                history_tool_calls_count: 0,
                seeded,
            },
        )
    }

    fn parse_sglang(
        text: &str,
        tools: Option<&[ChatCompletionTools]>,
        tool_choice: Option<&ChatCompletionToolChoiceOption>,
    ) -> ParsedOutput {
        parse_tool_calls(
            text,
            ResponseParseContext {
                response_parser: ResponseParser::QwenSglang,
                model_chat_format: ModelChatFormat::Qwen,
                tools,
                tool_choice,
                history_tool_calls_count: 0,
                seeded: true,
            },
        )
    }

    fn tools() -> Vec<ChatCompletionTools> {
        serde_json::from_value(serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "add",
                    "parameters": {"type": "object"}
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "foo",
                    "parameters": {"type": "object"}
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "bar",
                    "parameters": {"type": "object"}
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {"type": "object"}
                }
            }
        ]))
        .unwrap()
    }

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

        let invalid = serde_json::from_str::<Settings>(r#"{"response_parser":"strict"}"#);
        assert!(invalid.is_err());
    }

    #[test]
    fn single_tool_call() {
        let text =
            "<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}\n</tool_call>";
        let parsed = parse_permissive(text, true);
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
        let tool_calls = parsed.assistant_tool_calls().unwrap();
        assert_eq!(tool_calls.len(), 1);
        match &tool_calls[0] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.id, "call_00000000000000000000000000000000");
                assert_eq!(tc.function.name, "add");
                assert_eq!(tc.function.arguments, "{\"a\":1,\"b\":2}");
            }
            _ => panic!("expected Function variant"),
        }
    }

    #[test]
    fn multiple_tool_calls() {
        let text = "<tool_call>\n{\"name\": \"foo\", \"arguments\": {}}\n</tool_call>\n<tool_call>\n{\"name\": \"bar\", \"arguments\": {\"x\": 1}}\n</tool_call>";
        let parsed = parse_permissive(text, true);
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
        let tool_calls = parsed.assistant_tool_calls().unwrap();
        assert_eq!(tool_calls.len(), 2);
        match &tool_calls[0] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.id, "call_00000000000000000000000000000000");
                assert_eq!(tc.function.name, "foo");
            }
            _ => panic!("expected Function variant"),
        }
        match &tool_calls[1] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.id, "call_00000000000000000000000000000001");
                assert_eq!(tc.function.name, "bar");
            }
            _ => panic!("expected Function variant"),
        }
    }

    #[test]
    fn no_tool_calls() {
        let text = "Hello, how can I help you?";
        let parsed = parse_permissive(text, false);
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.assistant_tool_calls(), None);
        assert_eq!(parsed.finish_reason, FinishReason::Stop);
    }

    #[test]
    fn tool_call_with_surrounding_text() {
        let text = "Let me call a tool.\n<tool_call>\n{\"name\": \"search\", \"arguments\": {\"q\": \"test\"}}\n</tool_call>\nDone.";
        let parsed = parse_permissive(text, false);
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
        let tool_calls = parsed.assistant_tool_calls().unwrap();
        assert_eq!(tool_calls.len(), 1);
        match &tool_calls[0] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.function.name, "search");
            }
            _ => panic!("expected Function variant"),
        }
    }

    #[test]
    fn permissive_strips_thinking_before_tool_calls() {
        let text = "<think>\nprivate reasoning\n</think>\n\n<tool_call>\n{\"name\": \"search\", \"arguments\": {\"q\": \"test\"}}\n</tool_call>";
        let parsed = parse_permissive(text, true);
        assert_eq!(
            parsed.assistant_content(),
            Some(
                "\n\n<tool_call>\n{\"name\": \"search\", \"arguments\": {\"q\": \"test\"}}\n</tool_call>"
                    .to_string()
            )
        );
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
        let tool_calls = parsed.assistant_tool_calls().unwrap();
        assert_eq!(tool_calls.len(), 1);
        match &tool_calls[0] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.id, "call_00000000000000000000000000000000");
                assert_eq!(tc.function.name, "search");
            }
            _ => panic!("expected Function variant"),
        }
    }

    #[test]
    fn permissive_strips_thinking_without_tool_calls() {
        let text = "<think>\nprivate reasoning\n</think>\n2";
        let parsed = parse_permissive(text, true);
        assert_eq!(parsed.assistant_content(), Some("\n2".to_string()));
        assert_eq!(parsed.finish_reason, FinishReason::Stop);
        assert!(parsed.assistant_tool_calls().is_none());
    }

    #[test]
    fn permissive_strips_incomplete_thinking_without_tool_calls() {
        let text = "<think>\nprivate reasoning";
        let parsed = parse_permissive(text, true);
        assert_eq!(parsed.assistant_content(), Some(String::new()));
        assert_eq!(parsed.finish_reason, FinishReason::Stop);
        assert!(parsed.assistant_tool_calls().is_none());
    }

    #[test]
    fn permissive_strips_unmatched_closing_thinking_prefix() {
        let text = "private reasoning</think>\n2";
        let parsed = parse_permissive(text, true);
        assert_eq!(parsed.assistant_content(), Some("\n2".to_string()));
        assert_eq!(parsed.finish_reason, FinishReason::Stop);
        assert!(parsed.assistant_tool_calls().is_none());
    }

    #[test]
    fn permissive_does_not_parse_tool_calls_inside_thinking() {
        let text = "Visible. <think>\n<tool_call>\n{\"name\": \"hidden\", \"arguments\": {}}\n</tool_call>\n</think>\n<tool_call>\n{\"name\": \"actual\", \"arguments\": {}}\n</tool_call>";
        let parsed = parse_permissive(text, true);
        assert_eq!(
            parsed.assistant_content(),
            Some(
                "Visible. \n<tool_call>\n{\"name\": \"actual\", \"arguments\": {}}\n</tool_call>"
                    .to_string()
            )
        );
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
        let tool_calls = parsed.assistant_tool_calls().unwrap();
        assert_eq!(tool_calls.len(), 1);
        match &tool_calls[0] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.function.name, "actual");
            }
            _ => panic!("expected Function variant"),
        }
    }

    #[test]
    fn malformed_json_returns_parse_failure() {
        let text = "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"sed -i 's/foo/c\\        bar' file.py\"}}\n</tool_call>";
        let parsed = parse_permissive(text, true);
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
        let tool_calls = parsed.assistant_tool_calls().unwrap();
        assert_eq!(tool_calls.len(), 1);
        match &tool_calls[0] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.function.name, "parse_failure");
                assert_eq!(
                    tc.function.arguments,
                    "{\"name\": \"bash\", \"arguments\": {\"command\": \"sed -i 's/foo/c\\        bar' file.py\"}}"
                );
            }
            _ => panic!("expected Function variant"),
        }
    }

    #[test]
    fn unmatched_tool_call_after_stripped_thinking_does_not_panic() {
        let text = format!(
            "<think>{}</think>answer\n<tool_call>\n{{\"name\": \"bash\"",
            "x".repeat(1024)
        );
        let expected_content = "answer\n<tool_call>\n{\"name\": \"bash\"";

        let parsed = parse_permissive(&text, true);

        assert_eq!(
            parsed.assistant_content(),
            Some(expected_content.to_string())
        );
        assert_eq!(parsed.assistant_tool_calls(), None);
        assert_eq!(parsed.finish_reason, FinishReason::Stop);
    }

    #[test]
    fn mixed_valid_and_malformed_tool_calls() {
        let text = "<tool_call>\n{\"name\": \"foo\", \"arguments\": {}}\n</tool_call>\n<tool_call>\n{bad json}\n</tool_call>";
        let parsed = parse_permissive(text, true);
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
        let tool_calls = parsed.assistant_tool_calls().unwrap();
        assert_eq!(tool_calls.len(), 2);
        match &tool_calls[0] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.function.name, "foo");
                assert_eq!(tc.function.arguments, "{}");
            }
            _ => panic!("expected Function variant"),
        }
        match &tool_calls[1] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.function.name, "parse_failure");
                assert_eq!(tc.function.arguments, "{bad json}");
            }
            _ => panic!("expected Function variant"),
        }
    }

    #[test]
    fn qwen_sglang_requires_exact_markers() {
        let tools = tools();
        for text in [
            "<tool_call>{\"name\":\"add\",\"arguments\":{}}</tool_call>",
            "<tool_call>{\"name\":\"add\",\"arguments\":{}}\n</tool_call>",
        ] {
            let parsed = parse_sglang(text, Some(&tools), None);
            assert_eq!(parsed.assistant_content(), Some(text.to_string()));
            assert_eq!(parsed.assistant_tool_calls(), None);
            assert_eq!(parsed.finish_reason, FinishReason::Stop);
        }

        let missing_newline_before_close =
            "<tool_call>\n{\"name\":\"add\",\"arguments\":{}}</tool_call>";
        let parsed = parse_sglang(missing_newline_before_close, Some(&tools), None);
        assert_eq!(
            parsed.assistant_content(),
            Some(missing_newline_before_close.to_string())
        );
        assert_eq!(parsed.assistant_tool_calls(), None);
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
    }

    #[test]
    fn qwen_sglang_skips_malformed_json() {
        let tools = tools();
        let text = "<tool_call>\n{bad json}\n</tool_call>";
        let parsed = parse_sglang(text, Some(&tools), None);
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.assistant_tool_calls(), None);
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
    }

    #[test]
    fn qwen_sglang_respects_no_tools_and_tool_choice_none() {
        let tools = tools();
        let text = "<tool_call>\n{\"name\":\"add\",\"arguments\":{\"a\":1}}\n</tool_call>";
        let parsed_without_tools = parse_sglang(text, None, None);
        assert_eq!(parsed_without_tools.assistant_tool_calls(), None);
        assert_eq!(
            parsed_without_tools.assistant_content(),
            Some(text.to_string())
        );

        let none_choice = ChatCompletionToolChoiceOption::Mode(ToolChoiceOptions::None);
        let parsed_none_choice = parse_sglang(text, Some(&tools), Some(&none_choice));
        assert_eq!(parsed_none_choice.assistant_tool_calls(), None);
        assert_eq!(
            parsed_none_choice.assistant_content(),
            Some(text.to_string())
        );
    }

    #[test]
    fn qwen_sglang_required_tool_choice_uses_json_array() {
        let tools = tools();
        let required_choice = ChatCompletionToolChoiceOption::Mode(ToolChoiceOptions::Required);
        let text = r#"[{"name":"add","parameters":{"a":1}}]"#;
        let parsed = parse_sglang(text, Some(&tools), Some(&required_choice));
        assert_eq!(parsed.assistant_content(), None);
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
        let tool_calls = parsed.assistant_tool_calls().unwrap();
        assert_eq!(tool_calls.len(), 1);
        match &tool_calls[0] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.function.name, "add");
                assert_eq!(tc.function.arguments, "{\"a\":1}");
            }
            _ => panic!("expected Function variant"),
        }
    }

    #[test]
    fn qwen_sglang_required_tool_choice_keeps_unparseable_text() {
        let tools = tools();
        let required_choice = ChatCompletionToolChoiceOption::Mode(ToolChoiceOptions::Required);
        let text = "<tool_call>\n{\"name\":\"add\",\"arguments\":{\"a\":1}}\n</tool_call>";
        let parsed = parse_sglang(text, Some(&tools), Some(&required_choice));
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.assistant_tool_calls(), None);
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
    }

    #[test]
    fn qwen_sglang_parses_parameters_alias_and_removes_tool_blocks() {
        let tools = tools();
        let text = " Prefix text \n<tool_call>\n{\"name\":\"add\",\"parameters\":{\"a\":1}}\n</tool_call>\nignored";
        let parsed = parse_sglang(text, Some(&tools), None);
        assert_eq!(parsed.assistant_content(), Some("Prefix text".to_string()));
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
        let tool_calls = parsed.assistant_tool_calls().unwrap();
        assert_eq!(tool_calls.len(), 1);
        match &tool_calls[0] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.function.name, "add");
                assert_eq!(tc.function.arguments, "{\"a\":1}");
            }
            _ => panic!("expected Function variant"),
        }
    }
}
