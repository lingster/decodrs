//! Which `reasoning_effort` levels a chat template honours, found the way
//! llama.cpp's `jinja::caps` does: render one user turn per candidate level.
//!
//! * a level that makes the template raise is *rejected* (the server
//!   answers it with an error, except `none`, which also turns thinking off);
//! * a level that renders like an unknown level is not honoured;
//! * levels sharing a render are aliases and the last one is kept.

use serde_json::json;

use crate::template::ChatTemplate;

const CANDIDATES: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

#[derive(Clone, Debug, Default)]
pub struct EffortLevels {
    pub levels: Vec<String>,
    pub rejected: Vec<String>,
}

fn render(t: &ChatTemplate, effort: &str) -> Option<String> {
    t.render(&json!({
        "messages": [{"role": "user", "content": "User message"}],
        "enable_thinking": true,
        "reasoning_effort": effort,
        "reasoning_strength": effort,
    }))
    .ok()
}

impl EffortLevels {
    pub fn probe(t: &ChatTemplate) -> Self {
        if !t.source().contains("reasoning_effort") {
            return Self::default();
        }
        let unknown = render(t, "REASONING_EFFORT_UNKNOWN");
        let (mut renders, mut levels, mut rejected) = (Vec::new(), Vec::new(), Vec::new());
        for level in CANDIDATES {
            let Some(r) = render(t, level) else {
                if level != "none" {
                    rejected.push(level.to_string());
                }
                continue;
            };
            if Some(&r) == unknown.as_ref() {
                continue;
            }
            match renders.iter().position(|x| *x == r) {
                Some(i) => levels[i] = level.to_string(),
                None => {
                    renders.push(r);
                    levels.push(level.to_string());
                }
            }
        }
        if levels.is_empty() {
            rejected.clear();
        }
        Self { levels, rejected }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling_levels() {
        let t = ChatTemplate::new(include_str!("../tests/fixtures/inkling2/chat_template.jinja")).unwrap();
        let e = EffortLevels::probe(&t);
        assert_eq!(e.levels, ["none", "minimal", "low", "medium", "high", "max"]);
        assert!(e.rejected.is_empty());
    }

    #[test]
    fn template_without_effort() {
        let t = ChatTemplate::new("{{ messages }}").unwrap();
        assert!(EffortLevels::probe(&t).levels.is_empty());
    }
}
