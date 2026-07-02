use crate::normalized::NormalizedChatMessages;
use async_openai::types::chat::FinishReason;

use super::super::{
    ParsedOutput, ResponseParseContext, assistant_text, parse_sglang_json_array_tool_calls,
    sglang_tool_calls_from_json, sglang_tool_choice_uses_json_array,
};

pub(in crate::tool_calls) fn parse(text: &str, context: ResponseParseContext<'_>) -> ParsedOutput {
    const BOT_TOKEN: &str = "<tool_call>\n";
    const EOT_TOKEN: &str = "\n</tool_call>";

    // The "no tools declared / tool_choice=none" gate is applied by the shared
    // sglang entrypoint (`sglang_parse`) before reaching here, so this parser
    // only handles syntax.
    if sglang_tool_choice_uses_json_array(context.tool_choice) {
        return parse_sglang_json_array_tool_calls(text, context);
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

#[cfg(test)]
mod tests {
    use async_openai::types::chat::{
        ChatCompletionMessageToolCalls, ChatCompletionToolChoiceOption, ChatCompletionTools,
        FinishReason, ToolChoiceOptions,
    };

    use super::super::super::{ResponseParseContext, ResponseParser, parse_tool_calls};

    fn parse_sglang_with(
        text: &str,
        tools: Option<&[ChatCompletionTools]>,
        tool_choice: Option<&ChatCompletionToolChoiceOption>,
    ) -> super::ParsedOutput {
        parse_tool_calls(
            text,
            ResponseParseContext {
                response_parser: ResponseParser::QwenSglang,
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
    fn qwen_sglang_requires_exact_markers() {
        let tools = tools();
        for text in [
            "<tool_call>{\"name\":\"add\",\"arguments\":{}}</tool_call>",
            "<tool_call>{\"name\":\"add\",\"arguments\":{}}\n</tool_call>",
        ] {
            let parsed = parse_sglang_with(text, Some(&tools), None);
            assert_eq!(parsed.assistant_content(), Some(text.to_string()));
            assert_eq!(parsed.assistant_tool_calls(), None);
            assert_eq!(parsed.finish_reason, FinishReason::Stop);
        }

        let missing_newline_before_close =
            "<tool_call>\n{\"name\":\"add\",\"arguments\":{}}</tool_call>";
        let parsed = parse_sglang_with(missing_newline_before_close, Some(&tools), None);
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
        let parsed = parse_sglang_with(text, Some(&tools), None);
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.assistant_tool_calls(), None);
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
    }

    #[test]
    fn qwen_sglang_respects_no_tools_and_tool_choice_none() {
        let tools = tools();
        let text = "<tool_call>\n{\"name\":\"add\",\"arguments\":{\"a\":1}}\n</tool_call>";
        let parsed_without_tools = parse_sglang_with(text, None, None);
        assert_eq!(parsed_without_tools.assistant_tool_calls(), None);
        assert_eq!(
            parsed_without_tools.assistant_content(),
            Some(text.to_string())
        );

        let none_choice = ChatCompletionToolChoiceOption::Mode(ToolChoiceOptions::None);
        let parsed_none_choice = parse_sglang_with(text, Some(&tools), Some(&none_choice));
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
        let parsed = parse_sglang_with(text, Some(&tools), Some(&required_choice));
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
        let parsed = parse_sglang_with(text, Some(&tools), Some(&required_choice));
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.assistant_tool_calls(), None);
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
    }

    #[test]
    fn qwen_sglang_parses_parameters_alias_and_removes_tool_blocks() {
        let tools = tools();
        let text = " Prefix text \n<tool_call>\n{\"name\":\"add\",\"parameters\":{\"a\":1}}\n</tool_call>\nignored";
        let parsed = parse_sglang_with(text, Some(&tools), None);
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
