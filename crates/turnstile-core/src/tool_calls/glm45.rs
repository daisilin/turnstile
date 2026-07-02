use std::sync::OnceLock;

use async_openai::types::chat::{ChatCompletionTools, FinishReason};
use regex::Regex;
use serde_json::Value;

use crate::normalized::{NormalizedChatMessages, NormalizedToolCall};
use crate::python_compat;

use super::{ParsedOutput, ResponseParseContext, assistant_text, sglang_tool_exists, tool_call_id};

// These mirror SGLang's `Glm4MoeDetector` regexes verbatim (with `(?s)` =
// re.DOTALL). Matching the exact patterns keeps Turnstile bug-for-bug identical
// to SGLang, including subtle greedy/non-greedy and separator behavior.
fn func_call_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<tool_call>.*?</tool_call>").unwrap())
}

fn func_detail_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<tool_call>(.*?)(?:\\n|\n)(.*)</tool_call>").unwrap())
}

fn func_arg_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?s)<arg_key>(.*?)</arg_key>(?:\\n|\s)*<arg_value>(.*?)</arg_value>").unwrap()
    })
}

/// Port of SGLang's `Glm4MoeDetector` non-stream tool-call parser.
///
/// GLM-4.5 emits tool calls as
/// `<tool_call>FUNCTION_NAME\n<arg_key>KEY</arg_key>\n<arg_value>VALUE</arg_value>...\n</tool_call>`,
/// i.e. the function name on the first line followed by key/value pairs in XML
/// tags (not JSON). Argument values are coerced to the type declared by the
/// tool's JSON schema, falling back to JSON / Python-literal parsing.
pub(super) fn parse_sglang(text: &str, context: ResponseParseContext<'_>) -> ParsedOutput {
    const BOT_TOKEN: &str = "<tool_call>";

    // The "no tools declared / tool_choice=none" gate is applied by the shared
    // sglang entrypoint (`sglang_parse`) before reaching here, so this parser
    // only handles syntax.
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
    for block in func_call_regex().find_iter(text) {
        let Some((name, arguments)) = parse_tool_call_body(block.as_str(), context.tools) else {
            continue;
        };
        if !sglang_tool_exists(name, context.tools) {
            continue;
        }
        tool_calls.push(NormalizedToolCall::function(
            tool_call_id(&mut counter),
            name.to_string(),
            serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".to_string()),
        ));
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

/// Split one `<tool_call>...</tool_call>` block into the function name and parsed
/// arguments using SGLang's `func_detail_regex`. The name is everything up to the
/// first newline (real `\n` or literal backslash-n); a block with no separator
/// does not match the regex and yields no call.
fn parse_tool_call_body<'a>(
    block: &'a str,
    tools: Option<&[ChatCompletionTools]>,
) -> Option<(&'a str, Value)> {
    let captures = func_detail_regex().captures(block)?;
    let name = captures.get(1).map(|m| m.as_str()).unwrap_or("");
    let raw_arguments = captures.get(2).map(|m| m.as_str()).unwrap_or("");
    Some((name, parse_argument_pairs(name, raw_arguments, tools)))
}

fn parse_argument_pairs(
    func_name: &str,
    raw_arguments: &str,
    tools: Option<&[ChatCompletionTools]>,
) -> Value {
    let mut arguments = serde_json::Map::new();
    for captures in func_arg_regex().captures_iter(raw_arguments) {
        let key = captures.get(1).map(|m| m.as_str()).unwrap_or("").trim();
        let raw_value = captures.get(2).map(|m| m.as_str()).unwrap_or("").trim();
        let arg_type = argument_type(func_name, key, tools);
        arguments.insert(
            key.to_string(),
            parse_argument_value(raw_value, arg_type.as_deref()),
        );
    }
    Value::Object(arguments)
}

fn argument_type(
    func_name: &str,
    arg_key: &str,
    tools: Option<&[ChatCompletionTools]>,
) -> Option<String> {
    let parameters = tools?.iter().find_map(|tool| match tool {
        ChatCompletionTools::Function(function) if function.function.name == func_name => {
            function.function.parameters.as_ref()
        }
        _ => None,
    })?;
    let schema = parameters
        .get("properties")
        .and_then(Value::as_object)
        .and_then(|properties| properties.get(arg_key))?;
    infer_json_schema_type(schema)
}

fn infer_json_schema_type(schema: &Value) -> Option<String> {
    let object = schema.as_object()?;
    if let Some(value) = object.get("type") {
        if let Some(kind) = value.as_str() {
            return Some(kind.to_string());
        }
        if let Some(items) = value.as_array() {
            if let Some(kind) = items
                .iter()
                .filter_map(Value::as_str)
                .find(|kind| *kind != "null")
            {
                return Some(kind.to_string());
            }
            return Some("string".to_string());
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(items) = object.get(key).and_then(Value::as_array) {
            let types = items
                .iter()
                .filter_map(infer_json_schema_type)
                .collect::<Vec<String>>();
            if types.is_empty() {
                continue;
            }
            if types.iter().all(|kind| kind == &types[0]) {
                return Some(types[0].clone());
            }
            if types.iter().any(|kind| kind == "string") {
                return Some("string".to_string());
            }
            return Some(types[0].clone());
        }
    }
    if let Some(items) = object.get("enum").and_then(Value::as_array) {
        if items.is_empty() {
            return Some("string".to_string());
        }
        let mut types = items
            .iter()
            .map(enum_json_value_type)
            .collect::<Vec<&str>>();
        types.sort_unstable();
        types.dedup();
        if types.len() == 1 {
            return Some(types[0].to_string());
        }
        return Some("string".to_string());
    }
    if let Some(items) = object.get("allOf").and_then(Value::as_array) {
        for item in items {
            if let Some(kind) = infer_json_schema_type(item)
                && kind != "string"
            {
                return Some(kind);
            }
        }
        return Some("string".to_string());
    }
    if object.contains_key("properties") {
        return Some("object".to_string());
    }
    if object.contains_key("items") {
        return Some("array".to_string());
    }
    None
}

/// Ports the `enum` branch of SGLang's `infer_type_from_json_schema`: when a
/// schema has an `enum` but no explicit `type`, the type is inferred from the
/// JSON types of the concrete enum values (the caller in `infer_json_schema_type`
/// dedupes these and falls back to "string" when they disagree). This maps a
/// single enum value to its JSON-schema type name.
fn enum_json_value_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(number) if number.is_i64() || number.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn parse_argument_value(raw_value: &str, arg_type: Option<&str>) -> Value {
    let (parsed_value, is_good_json) = parse_json_value(raw_value)
        .map(|value| (value, true))
        .unwrap_or_else(|| (Value::String(raw_value.to_string()), false));

    match arg_type {
        Some("number") => match parsed_value {
            Value::String(value) if is_good_json => python_compat::parse_number(&value),
            value if is_good_json => value,
            _ => Value::String(raw_value.to_string()),
        },
        Some("string") => match parsed_value {
            Value::String(value) => Value::String(value),
            // SGLang serializes a dict/list coerced to string with
            // `json.dumps(..., ensure_ascii=False)`, i.e. Python's default
            // `(", ", ": ")` separators. That spacing is preserved verbatim
            // inside the resulting string value, so match it exactly.
            Value::Array(_) | Value::Object(_) => {
                Value::String(python_compat::python_json_dumps(&parsed_value))
            }
            value => Value::String(python_compat::value_to_python_string(value)),
        },
        _ => {
            if is_good_json {
                parsed_value
            } else {
                Value::String(raw_value.to_string())
            }
        }
    }
}

/// Port of SGLang's `_parse_arguments`: try strict JSON, then unescape via a
/// wrapper object, then a Python-literal subset (via `python_compat`).
fn parse_json_value(raw_value: &str) -> Option<Value> {
    if let Ok(value) = serde_json::from_str::<Value>(raw_value) {
        return Some(value);
    }

    let wrapped = format!(r#"{{"tmp": "{raw_value}"}}"#);
    let Ok(Value::Object(mut object)) = serde_json::from_str::<Value>(&wrapped) else {
        return python_compat::parse_python_literal_to_json_value(raw_value);
    };
    let Some(Value::String(unescaped)) = object.remove("tmp") else {
        return python_compat::parse_python_literal_to_json_value(raw_value);
    };
    serde_json::from_str::<Value>(&unescaped)
        .ok()
        .or_else(|| python_compat::parse_python_literal_to_json_value(raw_value))
}

#[cfg(test)]
mod tests {
    use async_openai::types::chat::{
        ChatCompletionMessageToolCalls, ChatCompletionToolChoiceOption, ChatCompletionTools,
        FinishReason, ToolChoiceOptions,
    };

    use super::super::{ResponseParseContext, ResponseParser, parse_tool_calls};
    use super::*;

    fn parse_glm45(
        text: &str,
        tools: Option<&[ChatCompletionTools]>,
        tool_choice: Option<&ChatCompletionToolChoiceOption>,
    ) -> ParsedOutput {
        parse_tool_calls(
            text,
            ResponseParseContext {
                response_parser: ResponseParser::Glm45Sglang,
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
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "a": {"type": "number"},
                            "b": {"type": "number"}
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "number"},
                            "metadata": {"type": "object"},
                            "items": {"type": "array"},
                            "notes": {"type": "string"}
                        }
                    }
                }
            }
        ]))
        .unwrap()
    }

    #[test]
    fn parses_xml_tool_call_and_removes_tool_block() {
        let tools = tools();
        let text = "Need a sum.\n<tool_call>add\n<arg_key>a</arg_key><arg_value>1</arg_value><arg_key>b</arg_key><arg_value>2</arg_value></tool_call>\nignored";
        let parsed = parse_glm45(text, Some(&tools), None);
        assert_eq!(parsed.assistant_content(), Some("Need a sum.".to_string()));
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
    fn parses_multiple_tool_calls() {
        let tools = tools();
        let text = "<tool_call>add\n<arg_key>a</arg_key><arg_value>1</arg_value><arg_key>b</arg_key><arg_value>2</arg_value></tool_call>\n<tool_call>weather\n<arg_key>city</arg_key><arg_value>SF</arg_value></tool_call>";
        let parsed = parse_glm45(text, Some(&tools), None);
        assert_eq!(parsed.assistant_content(), None);
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
        let tool_calls = parsed.assistant_tool_calls().unwrap();
        assert_eq!(tool_calls.len(), 2);
        match &tool_calls[0] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.id, "call_00000000000000000000000000000000");
                assert_eq!(tc.function.name, "add");
            }
            _ => panic!("expected Function variant"),
        }
        match &tool_calls[1] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.id, "call_00000000000000000000000000000001");
                assert_eq!(tc.function.name, "weather");
                assert_eq!(tc.function.arguments, "{\"city\":\"SF\"}");
            }
            _ => panic!("expected Function variant"),
        }
    }

    #[test]
    fn plain_text_without_tool_call_stays_content() {
        let tools = tools();
        let text = "Sure, the answer is 3.";
        let parsed = parse_glm45(text, Some(&tools), None);
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.assistant_tool_calls(), None);
        assert_eq!(parsed.finish_reason, FinishReason::Stop);
    }

    #[test]
    fn thinking_block_is_kept_in_content() {
        let tools = tools();
        let text = "<think>\nLet me add them.\n</think>\n<tool_call>add\n<arg_key>a</arg_key><arg_value>1</arg_value><arg_key>b</arg_key><arg_value>2</arg_value></tool_call>";
        let parsed = parse_glm45(text, Some(&tools), None);
        assert_eq!(
            parsed.assistant_content(),
            Some("<think>\nLet me add them.\n</think>".to_string())
        );
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
        assert_eq!(parsed.assistant_tool_calls().unwrap().len(), 1);
    }

    #[test]
    fn accepts_literal_newline_separator_and_coerces_schema_types() {
        let tools = tools();
        let text = "<tool_call>weather\\n<arg_key>city</arg_key>\\n<arg_value>{\"name\":\"北京\"}</arg_value><arg_key>days</arg_key><arg_value>\"3\"</arg_value><arg_key>metadata</arg_key><arg_value>{\"unit\":\"c\"}</arg_value></tool_call>";
        let parsed = parse_glm45(text, Some(&tools), None);
        assert_eq!(parsed.assistant_content(), None);
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
        let tool_calls = parsed.assistant_tool_calls().unwrap();
        assert_eq!(tool_calls.len(), 1);
        match &tool_calls[0] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.function.name, "weather");
                // `city` is declared as a string, so SGLang coerces the parsed
                // dict back to a string with `json.dumps(ensure_ascii=False)`,
                // which keeps Python's spaced `": "` separator inside the value.
                assert_eq!(
                    tc.function.arguments,
                    "{\"city\":\"{\\\"name\\\": \\\"北京\\\"}\",\"days\":3,\"metadata\":{\"unit\":\"c\"}}"
                );
            }
            _ => panic!("expected Function variant"),
        }
    }

    #[test]
    fn accepts_python_literal_argument_fallbacks() {
        let tools = tools();
        let text = "<tool_call>weather\n<arg_key>notes</arg_key><arg_value>'hello\\nworld'</arg_value><arg_key>metadata</arg_key><arg_value>{'enabled': True, 'missing': None}</arg_value><arg_key>items</arg_key><arg_value>['one', 2]</arg_value></tool_call>";
        let parsed = parse_glm45(text, Some(&tools), None);
        assert_eq!(parsed.assistant_content(), None);
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
        let tool_calls = parsed.assistant_tool_calls().unwrap();
        assert_eq!(tool_calls.len(), 1);
        match &tool_calls[0] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.function.name, "weather");
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(&tc.function.arguments).unwrap(),
                    serde_json::json!({
                        "notes": "hello\nworld",
                        "metadata": {"enabled": true, "missing": null},
                        "items": ["one", 2]
                    })
                );
            }
            _ => panic!("expected Function variant"),
        }
    }

    #[test]
    fn number_coercion_int_vs_float() {
        let tools = tools();
        let text = "<tool_call>add\n<arg_key>a</arg_key><arg_value>3</arg_value><arg_key>b</arg_key><arg_value>2.5</arg_value></tool_call>";
        let parsed = parse_glm45(text, Some(&tools), None);
        let tool_calls = parsed.assistant_tool_calls().unwrap();
        match &tool_calls[0] {
            ChatCompletionMessageToolCalls::Function(tc) => {
                assert_eq!(tc.function.arguments, "{\"a\":3,\"b\":2.5}");
            }
            _ => panic!("expected Function variant"),
        }
    }

    #[test]
    fn missing_name_separator_yields_no_call() {
        let tools = tools();
        let text = "<tool_call>add<arg_key>a</arg_key><arg_value>1</arg_value></tool_call>";
        let parsed = parse_glm45(text, Some(&tools), None);
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.assistant_tool_calls(), None);
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
    }

    #[test]
    fn truncated_tool_call_without_closing_yields_no_call() {
        let tools = tools();
        let text = "<tool_call>add\n<arg_key>a</arg_key><arg_value>1</arg_value>";
        let parsed = parse_glm45(text, Some(&tools), None);
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.assistant_tool_calls(), None);
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
    }

    #[test]
    fn respects_no_tools_and_tool_choice_none() {
        let tools = tools();
        let text = "<tool_call>add\n<arg_key>a</arg_key><arg_value>1</arg_value></tool_call>";
        let parsed_without_tools = parse_glm45(text, None, None);
        assert_eq!(
            parsed_without_tools.assistant_content(),
            Some(text.to_string())
        );
        assert_eq!(parsed_without_tools.assistant_tool_calls(), None);
        assert_eq!(parsed_without_tools.finish_reason, FinishReason::Stop);

        let none_choice = ChatCompletionToolChoiceOption::Mode(ToolChoiceOptions::None);
        let parsed_none_choice = parse_glm45(text, Some(&tools), Some(&none_choice));
        assert_eq!(
            parsed_none_choice.assistant_content(),
            Some(text.to_string())
        );
        assert_eq!(parsed_none_choice.assistant_tool_calls(), None);
        assert_eq!(parsed_none_choice.finish_reason, FinishReason::Stop);
    }

    #[test]
    fn skips_unknown_tools() {
        let tools = tools();
        let text = "<tool_call>missing\n<arg_key>a</arg_key><arg_value>1</arg_value></tool_call>";
        let parsed = parse_glm45(text, Some(&tools), None);
        assert_eq!(parsed.assistant_content(), Some(text.to_string()));
        assert_eq!(parsed.assistant_tool_calls(), None);
        assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
    }

    fn typed_tools() -> Vec<ChatCompletionTools> {
        serde_json::from_value(serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "number"},
                            "tags": {"type": "array"},
                            "opts": {"type": "object"},
                            "flag": {"type": "boolean"},
                            "count": {"type": "integer"}
                        }
                    }
                }
            }
        ]))
        .unwrap()
    }

    fn first_call_args(parsed: &ParsedOutput) -> String {
        match &parsed.assistant_tool_calls().unwrap()[0] {
            ChatCompletionMessageToolCalls::Function(tc) => tc.function.arguments.clone(),
            _ => panic!("expected Function variant"),
        }
    }

    // The following expectations were captured from SGLang 0.5.10.post1's
    // `FunctionCallParser(tools, "glm45").parse_non_stream(...)`, then compacted
    // (the oracle/Turnstile both serialize the outer arguments object compactly).

    #[test]
    fn whitespace_and_escaped_newline_separators_between_key_and_value() {
        let tools = typed_tools();
        let text = "<tool_call>weather\n<arg_key>city</arg_key>  \\n <arg_value>SF</arg_value></tool_call>";
        let parsed = parse_glm45(text, Some(&tools), None);
        assert_eq!(first_call_args(&parsed), "{\"city\":\"SF\"}");
    }

    #[test]
    fn missing_arg_value_makes_greedy_key_like_sglang() {
        // SGLang's non-greedy arg_key but greedy-enough findall consumes the
        // intervening tags so the key becomes "city</arg_key><arg_key>days".
        let tools = typed_tools();
        let text = "<tool_call>weather\n<arg_key>city</arg_key><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>";
        let parsed = parse_glm45(text, Some(&tools), None);
        assert_eq!(
            first_call_args(&parsed),
            "{\"city</arg_key><arg_key>days\":3}"
        );
    }

    #[test]
    fn coerces_boolean_integer_array_object_types() {
        let tools = typed_tools();
        let text = "<tool_call>weather\n<arg_key>flag</arg_key><arg_value>true</arg_value><arg_key>count</arg_key><arg_value>5</arg_value><arg_key>tags</arg_key><arg_value>[\"a\",\"b\"]</arg_value><arg_key>opts</arg_key><arg_value>{\"x\":1}</arg_value></tool_call>";
        let parsed = parse_glm45(text, Some(&tools), None);
        assert_eq!(
            serde_json::from_str::<Value>(&first_call_args(&parsed)).unwrap(),
            serde_json::json!({"flag": true, "count": 5, "tags": ["a", "b"], "opts": {"x": 1}})
        );
    }

    #[test]
    fn integer_typed_value_that_is_not_json_falls_back_to_string() {
        let tools = typed_tools();
        let text =
            "<tool_call>weather\n<arg_key>count</arg_key><arg_value>abc</arg_value></tool_call>";
        let parsed = parse_glm45(text, Some(&tools), None);
        assert_eq!(first_call_args(&parsed), "{\"count\":\"abc\"}");
    }
}
