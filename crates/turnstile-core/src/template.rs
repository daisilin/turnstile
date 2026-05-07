use minijinja::{Error, ErrorKind, Value};

const QWEN_SUFFIX_TEMPLATE: &str = r#"
{% for turn in turns -%}
{% if turn.role == "user" -%}
<|im_start|>user
{{ turn.content }}<|im_end|>
{% elif turn.role == "tool" -%}
<|im_start|>user
{% for content in turn.tool_responses -%}
<tool_response>
{{ content }}
</tool_response>
{% endfor -%}
<|im_end|>
{% endif -%}
{% endfor -%}
<|im_start|>assistant
"#;

pub fn build_environment(template_str: String) -> minijinja::Environment<'static> {
    let mut env = minijinja::Environment::new();
    env.add_filter("tojson", python_tojson);
    env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
        Err(Error::new(ErrorKind::InvalidOperation, msg))
    });
    env.set_unknown_method_callback(|_state, value, method, args| match method {
        "startswith" => str_startswith(value, args),
        "endswith" => str_endswith(value, args),
        "strip" => str_strip(value),
        "lstrip" => str_lstrip(value),
        "rstrip" => str_rstrip(value),
        "split" => str_split(value, args),
        _ => Err(Error::new(
            ErrorKind::UnknownMethod,
            format!("object has no method named {method}"),
        )),
    });
    env.add_template_owned("chat".to_string(), template_str)
        .expect("failed to compile chat template");
    env.add_template_owned("qwen_suffix".to_string(), QWEN_SUFFIX_TEMPLATE.to_string())
        .expect("failed to compile qwen suffix template");
    env
}

fn require_str<'a>(value: &'a Value, method: &str) -> Result<&'a str, Error> {
    value.as_str().ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidOperation,
            format!("{method} requires a string"),
        )
    })
}

fn require_str_arg<'a>(args: &'a [Value], method: &str) -> Result<&'a str, Error> {
    args.first().and_then(|a| a.as_str()).ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidOperation,
            format!("{method} requires a string argument"),
        )
    })
}

fn str_startswith(value: &Value, args: &[Value]) -> Result<Value, Error> {
    let s = require_str(value, "startswith")?;
    let prefix = require_str_arg(args, "startswith")?;
    Ok(Value::from(s.starts_with(prefix)))
}

fn str_endswith(value: &Value, args: &[Value]) -> Result<Value, Error> {
    let s = require_str(value, "endswith")?;
    let suffix = require_str_arg(args, "endswith")?;
    Ok(Value::from(s.ends_with(suffix)))
}

fn str_strip(value: &Value) -> Result<Value, Error> {
    let s = require_str(value, "strip")?;
    Ok(Value::from(s.trim()))
}

fn str_lstrip(value: &Value) -> Result<Value, Error> {
    let s = require_str(value, "lstrip")?;
    Ok(Value::from(s.trim_start()))
}

fn str_rstrip(value: &Value) -> Result<Value, Error> {
    let s = require_str(value, "rstrip")?;
    Ok(Value::from(s.trim_end()))
}

fn str_split(value: &Value, args: &[Value]) -> Result<Value, Error> {
    let s = require_str(value, "split")?;
    let sep = args.first().and_then(|a| a.as_str());
    let parts: Vec<Value> = match sep {
        Some(sep) => s.split(sep).map(Value::from).collect(),
        None => s.split_whitespace().map(Value::from).collect(),
    };
    Ok(Value::from(parts))
}

// Python Jinja2's tojson uses `json.dumps(sort_keys=True)` which defaults to
// separators (", ", ": "). minijinja's built-in tojson uses serde_json's compact
// format with no spaces. This custom filter matches Python's behavior so that
// HuggingFace chat templates render identically.
fn python_tojson(value: Value, kwargs: minijinja::value::Kwargs) -> Result<Value, Error> {
    kwargs.assert_all_used()?;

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
    serde::Serialize::serialize(&value, &mut ser).map_err(|e| {
        Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON").with_source(e)
    })?;
    let s = String::from_utf8(buf)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, "invalid UTF-8").with_source(e))?;
    Ok(Value::from_safe_string(s))
}
