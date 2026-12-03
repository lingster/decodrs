//! Source-level shims for Jinja constructs that minijinja does not know.
//!
//! * `{% generation %}` / `{% endgeneration %}` (the HF "assistant mask" block
//!   tags, used by the Inkling 2 template). llama.cpp renders their body
//!   as-is, so each tag becomes an empty comment that keeps the tag's
//!   whitespace-control markers.

use std::borrow::Cow;

fn is_generation_tag(core: &str) -> bool {
    matches!(core, "generation" | "endgeneration")
}

/// Rewrite `source` so that minijinja can compile it.
pub fn shim_source(source: &str) -> Cow<'_, str> {
    if !source.contains("generation") {
        return Cow::Borrowed(source);
    }
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find("{%") {
        let Some(len) = rest[start + 2..].find("%}") else {
            break;
        };
        let inner = &rest[start + 2..start + 2 + len];
        let core = inner.trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
        out.push_str(&rest[..start]);
        if is_generation_tag(core) {
            let left = if inner.starts_with('-') { "-" } else { "" };
            let right = if inner.ends_with('-') { "-" } else { "" };
            out.push_str(&format!("{{#{left} {right}#}}"));
        } else {
            out.push_str(&rest[start..start + 2 + len + 2]);
        }
        rest = &rest[start + 2 + len + 2..];
    }
    out.push_str(rest);
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_tags_become_comments() {
        let s = shim_source("a{%- generation -%}b{{ x }}{%- endgeneration -%}c{% generation %}d");
        assert_eq!(s, "a{#- -#}b{{ x }}{#- -#}c{# #}d");
    }

    #[test]
    fn other_sources_untouched() {
        assert!(matches!(shim_source("{% if generation_x %}{% endif %}"), Cow::Owned(_)));
        assert_eq!(shim_source("{% if generation_x %}{% endif %}"), "{% if generation_x %}{% endif %}");
        assert!(matches!(shim_source("{{ x }}"), Cow::Borrowed(_)));
    }
}
