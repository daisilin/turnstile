use async_openai::types::chat::FinishReason;

use crate::normalized::{NormalizedChatMessages, NormalizedToolCall};

use super::super::{ParsedOutput, ResponseParseContext, tool_call_id};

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

/// Turnstile's permissive parser. Unlike the SGLang-parity parsers, it always
/// strips `<think>` reasoning from the assistant content — even when no tools
/// are declared — and only then extracts any `<tool_call>` blocks it finds.
pub(in crate::tool_calls) fn parse(text: &str, context: ResponseParseContext<'_>) -> ParsedOutput {
    let mut counter = if context.seeded { Some(0u32) } else { None };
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

#[cfg(test)]
mod tests {
    use async_openai::types::chat::{ChatCompletionMessageToolCalls, FinishReason};

    use super::super::super::{ResponseParseContext, ResponseParser, parse_tool_calls};

    fn parse_permissive_seeded(text: &str, seeded: bool) -> super::ParsedOutput {
        parse_tool_calls(
            text,
            ResponseParseContext {
                response_parser: ResponseParser::QwenPermissive,
                tools: None,
                tool_choice: None,
                history_tool_calls_count: 0,
                seeded,
            },
        )
    }

    #[test]
    fn single_tool_call() {
        let text =
            "<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}\n</tool_call>";
        let parsed = parse_permissive_seeded(text, true);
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
        let parsed = parse_permissive_seeded(text, true);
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
        let parsed = parse_permissive_seeded(text, false);
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.assistant_tool_calls(), None);
        assert_eq!(parsed.finish_reason, FinishReason::Stop);
    }

    #[test]
    fn tool_call_with_surrounding_text() {
        let text = "Let me call a tool.\n<tool_call>\n{\"name\": \"search\", \"arguments\": {\"q\": \"test\"}}\n</tool_call>\nDone.";
        let parsed = parse_permissive_seeded(text, false);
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
        let parsed = parse_permissive_seeded(text, true);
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
        let parsed = parse_permissive_seeded(text, true);
        assert_eq!(parsed.assistant_content(), Some("\n2".to_string()));
        assert_eq!(parsed.finish_reason, FinishReason::Stop);
        assert!(parsed.assistant_tool_calls().is_none());
    }

    #[test]
    fn permissive_strips_incomplete_thinking_without_tool_calls() {
        let text = "<think>\nprivate reasoning";
        let parsed = parse_permissive_seeded(text, true);
        assert_eq!(parsed.assistant_content(), Some(String::new()));
        assert_eq!(parsed.finish_reason, FinishReason::Stop);
        assert!(parsed.assistant_tool_calls().is_none());
    }

    #[test]
    fn permissive_strips_unmatched_closing_thinking_prefix() {
        let text = "private reasoning</think>\n2";
        let parsed = parse_permissive_seeded(text, true);
        assert_eq!(parsed.assistant_content(), Some("\n2".to_string()));
        assert_eq!(parsed.finish_reason, FinishReason::Stop);
        assert!(parsed.assistant_tool_calls().is_none());
    }

    #[test]
    fn permissive_does_not_parse_tool_calls_inside_thinking() {
        let text = "Visible. <think>\n<tool_call>\n{\"name\": \"hidden\", \"arguments\": {}}\n</tool_call>\n</think>\n<tool_call>\n{\"name\": \"actual\", \"arguments\": {}}\n</tool_call>";
        let parsed = parse_permissive_seeded(text, true);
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
        let parsed = parse_permissive_seeded(text, true);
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

        let parsed = parse_permissive_seeded(&text, true);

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
        let parsed = parse_permissive_seeded(text, true);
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
