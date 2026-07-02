use minijinja::{Error, ErrorKind, Value};

pub fn build_environment(template_str: String) -> minijinja::Environment<'static> {
    let mut env = minijinja::Environment::new();
    // HuggingFace/SGLang compile chat templates with trim_blocks and
    // lstrip_blocks enabled. Qwen templates are written with `{%- -%}` so this
    // is a no-op for them, but GLM-4.5's template relies on it to swallow the
    // newline after plain `{% for %}`/`{% if %}` block tags.
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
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
        "items" => value_items(value),
        _ => Err(Error::new(
            ErrorKind::UnknownMethod,
            format!("object has no method named {method}"),
        )),
    });
    env.add_template_owned("chat".to_string(), template_str)
        .expect("failed to compile chat template");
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

fn value_items(value: &Value) -> Result<Value, Error> {
    let object = value.as_object().ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidOperation,
            "items requires a mapping value",
        )
    })?;
    let pairs = object.try_iter_pairs().ok_or_else(|| {
        Error::new(
            ErrorKind::InvalidOperation,
            "items requires a mapping value",
        )
    })?;
    Ok(Value::from(
        pairs
            .map(|(key, value)| Value::from(vec![key, value]))
            .collect::<Vec<Value>>(),
    ))
}

// Python Jinja2's tojson uses `json.dumps(sort_keys=True)` which defaults to
// separators (", ", ": "). minijinja's built-in tojson uses serde_json's compact
// format with no spaces. This custom filter matches Python's behavior so that
// HuggingFace chat templates render identically.
fn python_tojson(value: Value, kwargs: minijinja::value::Kwargs) -> Result<Value, Error> {
    // GLM-4.5's template calls `tojson(ensure_ascii=False)`. serde_json never
    // escapes non-ASCII, so accepting and ignoring the kwarg already produces
    // the requested behavior.
    let _ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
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

#[cfg(test)]
mod tests {
    use super::build_environment;

    #[test]
    fn tojson_accepts_ensure_ascii_keyword() {
        let env = build_environment(r#"{{ value | tojson(ensure_ascii=False) }}"#.to_string());
        let template = env.get_template("chat").unwrap();
        let rendered = template
            .render(minijinja::context! {
                value => serde_json::json!({"city": "北京"}),
            })
            .unwrap();

        assert_eq!(rendered, r#"{"city": "北京"}"#);
    }

    #[test]
    fn items_method_returns_key_value_pairs() {
        let env = build_environment(
            r#"{% for key, value in items.items() %}{{ key }}={{ value }};{% endfor %}"#
                .to_string(),
        );
        let template = env.get_template("chat").unwrap();
        let rendered = template
            .render(minijinja::context! {
                items => serde_json::json!({"city": "San Francisco", "unit": "c"}),
            })
            .unwrap();

        assert_eq!(rendered, "city=San Francisco;unit=c;");
    }
}
