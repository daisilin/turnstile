//! Small reproductions of Python behaviors that SGLang's response parsers rely
//! on, ported to Rust so Turnstile produces byte-for-byte identical output.
//!
//! These are not GLM- or model-specific: SGLang leans on Python idioms
//! (`ast.literal_eval`, `json.dumps(..., ensure_ascii=False)`, `str()`) when
//! coercing tool-call arguments, and any SGLang-compatible parser we port is
//! likely to need the same. They live here rather than inside one parser so they
//! can be shared and tested in isolation.
//!
//! The hand-rolled implementations are verified against real SGLang output via
//! the tokenization fixtures; an off-the-shelf crate (e.g. `py_literal`) could
//! replace `parse_python_literal_to_json_value` later, but would need its own
//! parity verification before swapping it into this path.

use serde_json::Value;

/// Parse a Python literal into a JSON value, mirroring a subset of Python's
/// `ast.literal_eval`: `True`/`False`/`None`, single- or double-quoted strings,
/// numeric literals, and list/tuple/dict literals (recursively). Returns `None`
/// when the input is not a complete, well-formed literal.
///
/// SGLang uses `ast.literal_eval` as the last-resort fallback when a tool-call
/// argument is neither valid JSON nor JSON-after-unescaping, so reproducing it
/// keeps argument parsing bug-for-bug compatible.
pub(crate) fn parse_python_literal_to_json_value(text: &str) -> Option<Value> {
    PythonLiteralParser::parse(text)
}

/// Parse a numeric token the way Python would interpret a numeric literal:
/// integers stay integers, anything with a `.`/`e`/`E` becomes a float. Falls
/// back to a string `Value` when the token does not parse as a number.
///
/// Shared by the literal parser (numeric literals inside lists/dicts) and by
/// SGLang's `number`-typed argument coercion.
pub(crate) fn parse_number(value: &str) -> Value {
    if value.contains('.') || value.contains('e') || value.contains('E') {
        value
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map(Value::Number)
            .unwrap_or_else(|| Value::String(value.to_string()))
    } else {
        value
            .parse::<i64>()
            .map(serde_json::Number::from)
            .map(Value::Number)
            .unwrap_or_else(|_| Value::String(value.to_string()))
    }
}

/// Serialize a value the way Python's `json.dumps(value, ensure_ascii=False)`
/// does: spaced `", "` / `": "` separators and no non-ASCII escaping. SGLang
/// uses this when coercing a parsed dict/list into a `string`-typed argument,
/// and the spacing is preserved inside the resulting string value.
pub(crate) fn python_json_dumps(value: &Value) -> String {
    struct PythonJsonFormatter;

    impl serde_json::ser::Formatter for PythonJsonFormatter {
        fn begin_object_value<W: ?Sized + std::io::Write>(
            &mut self,
            w: &mut W,
        ) -> std::io::Result<()> {
            w.write_all(b": ")
        }
        fn begin_array_value<W: ?Sized + std::io::Write>(
            &mut self,
            w: &mut W,
            first: bool,
        ) -> std::io::Result<()> {
            if first { Ok(()) } else { w.write_all(b", ") }
        }
        fn begin_object_key<W: ?Sized + std::io::Write>(
            &mut self,
            w: &mut W,
            first: bool,
        ) -> std::io::Result<()> {
            if first { Ok(()) } else { w.write_all(b", ") }
        }
    }

    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PythonJsonFormatter);
    if serde::Serialize::serialize(value, &mut ser).is_err() {
        return value.to_string();
    }
    String::from_utf8(buf).unwrap_or_else(|_| value.to_string())
}

/// Render a scalar the way Python's `str()` would when coercing to a string:
/// `None`/`True`/`False` capitalized, numbers/strings as-is. Composite values
/// fall back to their JSON rendering (callers handle dict/list separately via
/// [`python_json_dumps`]).
pub(crate) fn value_to_python_string(value: Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => text,
        Value::Array(_) | Value::Object(_) => value.to_string(),
    }
}

/// A small subset of Python's `ast.literal_eval`: handles `True`/`False`/`None`,
/// single- or double-quoted strings, numeric literals, and list/tuple/dict
/// literals (recursively). Used as a last-resort fallback to match SGLang.
struct PythonLiteralParser<'a> {
    text: &'a str,
    idx: usize,
}

impl<'a> PythonLiteralParser<'a> {
    fn parse(text: &'a str) -> Option<Value> {
        let mut parser = Self { text, idx: 0 };
        let value = parser.parse_value()?;
        parser.skip_whitespace();
        if parser.idx == parser.text.len() {
            Some(value)
        } else {
            None
        }
    }

    fn parse_value(&mut self) -> Option<Value> {
        self.skip_whitespace();
        if self.consume_keyword("True") {
            return Some(Value::Bool(true));
        }
        if self.consume_keyword("False") {
            return Some(Value::Bool(false));
        }
        if self.consume_keyword("None") {
            return Some(Value::Null);
        }

        match self.peek_char()? {
            '\'' | '"' => self.parse_string().map(Value::String),
            '[' => self.parse_sequence('[', ']'),
            '(' => self.parse_sequence('(', ')'),
            '{' => self.parse_dict(),
            '+' | '-' | '0'..='9' => self.parse_numeric_literal(),
            _ => None,
        }
    }

    fn parse_sequence(&mut self, open: char, close: char) -> Option<Value> {
        self.consume_char(open)?;
        let mut values = Vec::new();
        loop {
            self.skip_whitespace();
            if self.consume_char(close).is_some() {
                break;
            }

            values.push(self.parse_value()?);
            self.skip_whitespace();
            if self.consume_char(',').is_some() {
                continue;
            }
            self.consume_char(close)?;
            break;
        }
        Some(Value::Array(values))
    }

    fn parse_dict(&mut self) -> Option<Value> {
        self.consume_char('{')?;
        let mut object = serde_json::Map::new();
        loop {
            self.skip_whitespace();
            if self.consume_char('}').is_some() {
                break;
            }

            let key = value_as_object_key(self.parse_value()?);
            self.skip_whitespace();
            self.consume_char(':')?;
            let value = self.parse_value()?;
            object.insert(key, value);
            self.skip_whitespace();
            if self.consume_char(',').is_some() {
                continue;
            }
            self.consume_char('}')?;
            break;
        }
        Some(Value::Object(object))
    }

    fn parse_string(&mut self) -> Option<String> {
        let quote = self.bump_char()?;
        let mut parsed = String::new();
        loop {
            let ch = self.bump_char()?;
            if ch == quote {
                return Some(parsed);
            }
            if ch != '\\' {
                parsed.push(ch);
                continue;
            }

            let escaped = self.bump_char()?;
            match escaped {
                '\\' | '\'' | '"' => parsed.push(escaped),
                'b' => parsed.push('\u{0008}'),
                'f' => parsed.push('\u{000c}'),
                'n' => parsed.push('\n'),
                'r' => parsed.push('\r'),
                't' => parsed.push('\t'),
                'u' => parsed.push(self.parse_hex_escape(4)?),
                'U' => parsed.push(self.parse_hex_escape(8)?),
                'x' => parsed.push(self.parse_hex_escape(2)?),
                '\n' => {}
                other => {
                    parsed.push('\\');
                    parsed.push(other);
                }
            }
        }
    }

    fn parse_numeric_literal(&mut self) -> Option<Value> {
        let start = self.idx;
        while let Some(ch) = self.peek_char() {
            if matches!(ch, '+' | '-' | '.' | '0'..='9' | 'e' | 'E') {
                self.bump_char();
            } else {
                break;
            }
        }
        let value = &self.text[start..self.idx];
        if value.is_empty() || matches!(value, "+" | "-" | ".") {
            return None;
        }
        Some(parse_number(value))
    }

    fn parse_hex_escape(&mut self, digits: usize) -> Option<char> {
        let mut codepoint = 0u32;
        for _ in 0..digits {
            let digit = self.bump_char()?.to_digit(16)?;
            codepoint = (codepoint << 4) + digit;
        }
        char::from_u32(codepoint)
    }

    fn consume_keyword(&mut self, keyword: &str) -> bool {
        let end = self.idx + keyword.len();
        if self.text.get(self.idx..end) != Some(keyword) {
            return false;
        }
        if self
            .text
            .get(end..)
            .and_then(|rest| rest.chars().next())
            .is_some_and(|ch| ch == '_' || ch.is_ascii_alphanumeric())
        {
            return false;
        }
        self.idx = end;
        true
    }

    fn consume_char(&mut self, expected: char) -> Option<char> {
        if self.peek_char()? != expected {
            return None;
        }
        self.bump_char()
    }

    fn skip_whitespace(&mut self) {
        while self.peek_char().is_some_and(char::is_whitespace) {
            self.bump_char();
        }
    }

    fn peek_char(&self) -> Option<char> {
        self.text[self.idx..].chars().next()
    }

    fn bump_char(&mut self) -> Option<char> {
        let ch = self.peek_char()?;
        self.idx += ch.len_utf8();
        Some(ch)
    }
}

fn value_as_object_key(value: Value) -> String {
    match value {
        Value::String(value) => value,
        Value::Null => "null".to_string(),
        Value::Bool(value) => value.to_string(),
        Value::Number(value) => value.to_string(),
        Value::Array(_) | Value::Object(_) => value.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_python_scalars_and_keywords() {
        assert_eq!(
            parse_python_literal_to_json_value("True"),
            Some(Value::Bool(true))
        );
        assert_eq!(
            parse_python_literal_to_json_value("False"),
            Some(Value::Bool(false))
        );
        assert_eq!(
            parse_python_literal_to_json_value("None"),
            Some(Value::Null)
        );
        // A bare keyword-like identifier is not a literal.
        assert_eq!(parse_python_literal_to_json_value("Trueish"), None);
    }

    #[test]
    fn parses_single_quoted_strings_with_escapes() {
        assert_eq!(
            parse_python_literal_to_json_value("'hello\\nworld'"),
            Some(Value::String("hello\nworld".to_string()))
        );
    }

    #[test]
    fn parses_nested_dicts_lists_and_tuples() {
        assert_eq!(
            parse_python_literal_to_json_value("{'enabled': True, 'missing': None}"),
            Some(serde_json::json!({"enabled": true, "missing": null}))
        );
        assert_eq!(
            parse_python_literal_to_json_value("['one', 2]"),
            Some(serde_json::json!(["one", 2]))
        );
        // Tuples parse as arrays.
        assert_eq!(
            parse_python_literal_to_json_value("(1, 2)"),
            Some(serde_json::json!([1, 2]))
        );
    }

    #[test]
    fn rejects_incomplete_or_trailing_input() {
        assert_eq!(parse_python_literal_to_json_value("[1, 2"), None);
        assert_eq!(parse_python_literal_to_json_value("1 2"), None);
    }

    #[test]
    fn parse_number_distinguishes_int_and_float() {
        assert_eq!(parse_number("3"), serde_json::json!(3));
        assert_eq!(parse_number("2.5"), serde_json::json!(2.5));
        // Not numeric -> string.
        assert_eq!(parse_number("abc"), Value::String("abc".to_string()));
    }

    #[test]
    fn python_json_dumps_uses_spaced_separators() {
        assert_eq!(
            python_json_dumps(&serde_json::json!({"name": "北京"})),
            "{\"name\": \"北京\"}"
        );
        assert_eq!(python_json_dumps(&serde_json::json!([1, 2])), "[1, 2]");
    }

    #[test]
    fn value_to_python_string_capitalizes_keywords() {
        assert_eq!(value_to_python_string(Value::Null), "None");
        assert_eq!(value_to_python_string(Value::Bool(true)), "True");
        assert_eq!(value_to_python_string(Value::Bool(false)), "False");
        assert_eq!(value_to_python_string(Value::String("x".to_string())), "x");
    }
}
