//! Jinja chat-template rendering with llama.cpp-compatible helpers.
//!
//! The model ships its chat template as GGUF metadata (`tokenizer.chat_template`).
//! llama.cpp renders it with its own Jinja engine (`common/jinja/*`); this module
//! uses `minijinja` and adds the pieces needed to match that engine's output
//! byte-for-byte for this template:
//!
//! * `tojson` behaves like Python's `json.dumps` as implemented by llama.cpp:
//!   `", "` / `": "` separators, insertion order kept, no HTML escaping, non-ASCII
//!   kept raw, floats printed like C++ `ostream << double` (`%g`, 6 digits).
//! * `raise_exception(msg)` aborts rendering with `msg`.
//! * `strftime_now(fmt)` formats the local time.
//! * Python string / dict / list methods (`startswith`, `strip`, `items`, ...)
//!   via `minijinja_contrib::pycompat`.
//! * `trim_blocks` + `lstrip_blocks` like HF transformers / llama.cpp.

use std::fmt::Write as _;

use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, Error, ErrorKind, UndefinedBehavior, Value};

const TEMPLATE_NAME: &str = "chat";

/// A compiled chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
    source: String,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate")
            .field("len", &self.source.len())
            .finish()
    }
}

impl ChatTemplate {
    /// Compile `source`. Fails on Jinja syntax errors.
    pub fn new(source: &str) -> Result<Self, String> {
        let mut env = Environment::new();
        let syntax = minijinja::syntax::SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .map_err(|e| e.to_string())?;
        env.set_syntax(syntax);
        env.set_undefined_behavior(UndefinedBehavior::Chainable);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson_filter);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", strftime_now);
        env.add_template_owned(TEMPLATE_NAME, crate::shim::shim_source(source).into_owned())
            .map_err(|e| format!("chat template parse error: {e:#}"))?;
        Ok(Self {
            env,
            source: source.to_string(),
        })
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    /// Render with a JSON object as the global context.
    pub fn render(&self, ctx: &serde_json::Value) -> Result<String, String> {
        let tmpl = self
            .env
            .get_template(TEMPLATE_NAME)
            .map_err(|e| e.to_string())?;
        tmpl.render(Value::from(minijinja::value::Serde(ctx)))
            .map_err(|e| {
                // Surface the raise_exception message itself when there is one.
                let mut msg = e.to_string();
                let mut src: Option<&dyn std::error::Error> = std::error::Error::source(&e);
                while let Some(s) = src {
                    msg = format!("{msg}: {s}");
                    src = s.source();
                }
                msg
            })
    }
}

fn raise_exception(msg: String) -> Result<Value, Error> {
    Err(Error::new(
        ErrorKind::InvalidOperation,
        format!("Jinja Exception: {msg}"),
    ))
}

fn strftime_now(fmt: String) -> Result<Value, Error> {
    let now = chrono::Local::now();
    let mut out = String::new();
    write!(out, "{}", now.format(&fmt))
        .map_err(|_| Error::new(ErrorKind::InvalidOperation, "invalid strftime format"))?;
    Ok(Value::from(out))
}

fn tojson_filter(value: &Value, kwargs: Kwargs) -> Result<Value, Error> {
    let indent: Option<Value> = kwargs.get("indent")?;
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let separators: Option<Value> = kwargs.get("separators")?;
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    kwargs.assert_all_used()?;
    let indent: i64 = match indent {
        Some(v) if v.is_integer() => v.as_i64().unwrap_or(-1),
        _ => -1,
    };
    let (mut item_sep, mut key_sep) = (
        if indent < 0 {
            ", ".to_string()
        } else {
            ",".to_string()
        },
        ": ".to_string(),
    );
    if let Some(seps) = separators {
        if let Ok(mut it) = seps.try_iter() {
            if let Some(a) = it.next() {
                item_sep = a.to_string();
            }
            if let Some(b) = it.next() {
                key_sep = b.to_string();
            }
        }
    }
    let opts = JsonOpts {
        indent,
        item_sep: &item_sep,
        key_sep: &key_sep,
        sort_keys: sort_keys.unwrap_or(false),
        ensure_ascii: ensure_ascii.unwrap_or(false),
    };
    let mut out = String::new();
    value_to_json(&mut out, value, 0, &opts)?;
    Ok(Value::from_safe_string(out))
}

struct JsonOpts<'a> {
    indent: i64,
    item_sep: &'a str,
    key_sep: &'a str,
    sort_keys: bool,
    ensure_ascii: bool,
}

fn json_escape_into(out: &mut String, s: &str, ensure_ascii: bool) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ensure_ascii && (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    let _ = write!(out, "\\u{:04x}", unit);
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Format a double like C++ `std::ostream << double` with default flags
/// (i.e. `printf("%g")` with precision 6).
pub fn format_float_like_cpp(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0".into()
        } else {
            "0".into()
        };
    }
    const P: i32 = 6;
    // Exponent after rounding to P significant digits.
    let sci = format!("{:.*e}", (P - 1) as usize, x);
    let (mant, exp) = sci.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if !(-4..P).contains(&exp) {
        let mant = strip_trailing_zeros(mant);
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{mant}e{sign}{:02}", exp.abs())
    } else {
        let decimals = (P - 1 - exp).max(0) as usize;
        strip_trailing_zeros(&format!("{:.*}", decimals, x)).to_string()
    }
}

fn strip_trailing_zeros(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

fn value_to_json(out: &mut String, v: &Value, lvl: usize, o: &JsonOpts) -> Result<(), Error> {
    let newline = |out: &mut String| {
        if o.indent >= 0 {
            out.push('\n');
        }
    };
    let pad = |out: &mut String, l: usize| {
        if o.indent > 0 {
            for _ in 0..(l * o.indent as usize) {
                out.push(' ');
            }
        }
    };
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            if v.is_integer() {
                out.push_str(&v.to_string());
            } else {
                let f: f64 = f64::try_from(v.clone()).unwrap_or(f64::NAN);
                out.push_str(&format_float_like_cpp(f));
            }
        }
        ValueKind::String => json_escape_into(out, v.as_str().unwrap_or_default(), o.ensure_ascii),
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<Value> = v.try_iter()?.collect();
            out.push('[');
            if !items.is_empty() {
                newline(out);
                for (i, item) in items.iter().enumerate() {
                    pad(out, lvl + 1);
                    value_to_json(out, item, lvl + 1, o)?;
                    if i + 1 < items.len() {
                        out.push_str(o.item_sep);
                    }
                    newline(out);
                }
                pad(out, lvl);
            }
            out.push(']');
        }
        ValueKind::Map => {
            let mut keys: Vec<Value> = v.try_iter()?.collect();
            if o.sort_keys {
                keys.sort_by_key(|a| a.to_string());
            }
            out.push('{');
            if !keys.is_empty() {
                newline(out);
                for (i, k) in keys.iter().enumerate() {
                    pad(out, lvl + 1);
                    json_escape_into(out, &k.to_string(), o.ensure_ascii);
                    out.push_str(o.key_sep);
                    let item = v.get_item(k)?;
                    value_to_json(out, &item, lvl + 1, o)?;
                    if i + 1 < keys.len() {
                        out.push_str(o.item_sep);
                    }
                    newline(out);
                }
                pad(out, lvl);
            }
            out.push('}');
        }
        _ => {
            // Bytes / plain objects: fall back to their string form.
            json_escape_into(out, &v.to_string(), o.ensure_ascii);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpp_float_format() {
        assert_eq!(format_float_like_cpp(1000.5), "1000.5");
        assert_eq!(format_float_like_cpp(0.1), "0.1");
        assert_eq!(format_float_like_cpp(2.0), "2");
        assert_eq!(format_float_like_cpp(150000.0), "150000");
        assert_eq!(format_float_like_cpp(1234567.0), "1.23457e+06");
        assert_eq!(format_float_like_cpp(0.0001), "0.0001");
        assert_eq!(format_float_like_cpp(0.00001), "1e-05");
        assert_eq!(format_float_like_cpp(-3.25), "-3.25");
        assert_eq!(format_float_like_cpp(999999.5), "1e+06");
    }

    #[test]
    fn tojson_python_style() {
        let t = ChatTemplate::new("{{ x | tojson }}|{{ x | tojson(indent=2) }}|{{ 'a' + 'b' }}")
            .unwrap();
        let out = t
            .render(&serde_json::json!({"x": {"b": [1, 2.5, "é<>&'\"\n"], "a": null, "t": true}}))
            .unwrap();
        assert_eq!(
            out,
            "{\"b\": [1, 2.5, \"é<>&'\\\"\\n\"], \"a\": null, \"t\": true}|{\n  \"b\": [\n    1,\n    2.5,\n    \"é<>&'\\\"\\n\"\n  ],\n  \"a\": null,\n  \"t\": true\n}|ab"
        );
    }

    #[test]
    fn raise_exception_message() {
        let t = ChatTemplate::new("{{ raise_exception('boom here') }}").unwrap();
        let err = t.render(&serde_json::json!({})).unwrap_err();
        assert!(err.contains("boom here"), "{err}");
    }

    #[test]
    fn python_methods() {
        let t = ChatTemplate::new(
            "{{ s.startswith('<a>') }} {{ s.endswith('</a>') }} {{ s.strip() }} {% for k, v in m.items() %}{{k}}={{v}};{% endfor %}",
        )
        .unwrap();
        let out = t
            .render(&serde_json::json!({"s": " <a>x</a> ", "m": {"z": 1, "a": 2}}))
            .unwrap();
        assert_eq!(out, "False False <a>x</a> z=1;a=2;");
    }
}
