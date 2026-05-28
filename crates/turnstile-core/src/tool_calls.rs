use async_openai::types::chat::{ChatCompletionMessageToolCalls, FinishReason};

use crate::normalized::{NormalizedChatMessages, NormalizedToolCall};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ToolCallFormat {
    QwenToolCall,
    Qwen3ToolCall,
}

#[derive(Clone)]
pub(crate) struct ParsedOutput {
    pub(crate) messages: NormalizedChatMessages,
    pub(crate) finish_reason: FinishReason,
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

pub(crate) fn parse_tool_calls(text: &str, format: ToolCallFormat, seeded: bool) -> ParsedOutput {
    match format {
        ToolCallFormat::QwenToolCall | ToolCallFormat::Qwen3ToolCall => {
            parse_qwen_tool_calls(text, seeded)
        }
    }
}

fn parse_qwen_tool_calls(text: &str, seeded: bool) -> ParsedOutput {
    let mut counter = if seeded { Some(0u32) } else { None };
    let mut tool_calls: Vec<NormalizedToolCall> = Vec::new();
    let mut search_from = text
        .rfind("</think>")
        .map(|i| i + "</think>".len())
        .unwrap_or(0);

    while let Some(start) = text[search_from..].find("<tool_call>") {
        let abs_start = search_from + start;
        let after_tag = abs_start + "<tool_call>".len();
        if let Some(end) = text[after_tag..].find("</tool_call>") {
            let abs_end = after_tag + end;
            let body = text[after_tag..abs_end].trim();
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
            search_from = text.len();
        }
    }

    let content = Some(text.to_string());

    if tool_calls.is_empty() {
        ParsedOutput {
            messages: NormalizedChatMessages::from_assistant_output(content, Vec::new()),
            finish_reason: FinishReason::Stop,
        }
    } else {
        ParsedOutput {
            messages: NormalizedChatMessages::from_assistant_output(content, tool_calls),
            finish_reason: FinishReason::ToolCalls,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_tool_call() {
        let text =
            "<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}\n</tool_call>";
        let parsed = parse_tool_calls(text, ToolCallFormat::QwenToolCall, true);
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
        let parsed = parse_tool_calls(text, ToolCallFormat::QwenToolCall, true);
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
        let parsed = parse_tool_calls(text, ToolCallFormat::QwenToolCall, false);
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.assistant_tool_calls(), None);
        assert_eq!(parsed.finish_reason, FinishReason::Stop);
    }

    #[test]
    fn tool_call_with_surrounding_text() {
        let text = "Let me call a tool.\n<tool_call>\n{\"name\": \"search\", \"arguments\": {\"q\": \"test\"}}\n</tool_call>\nDone.";
        let parsed = parse_tool_calls(text, ToolCallFormat::QwenToolCall, false);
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
    fn malformed_json_returns_parse_failure() {
        let text = "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"sed -i 's/foo/c\\        bar' file.py\"}}\n</tool_call>";
        let parsed = parse_tool_calls(text, ToolCallFormat::QwenToolCall, true);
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
    fn mixed_valid_and_malformed_tool_calls() {
        let text = "<tool_call>\n{\"name\": \"foo\", \"arguments\": {}}\n</tool_call>\n<tool_call>\n{bad json}\n</tool_call>";
        let parsed = parse_tool_calls(text, ToolCallFormat::QwenToolCall, true);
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
}
