//! Rendered prompts and parsed generations recorded from the reference
//! llama-server (`/apply-template`, `/v1/chat/completions`, `/completion`).

use bonsai_chat::{ChatDefaults, ChatFormatter, ParsedMessage};
use serde_json::Value;

const TEMPLATE: &str = include_str!("fixtures/inkling2/chat_template.jinja");

fn formatter() -> ChatFormatter {
    ChatFormatter::new(TEMPLATE, "", "<|content_model_end_sampling|>", ChatDefaults::default()).unwrap()
}

#[test]
fn format_is_selected_from_the_template() {
    assert_eq!(formatter().format().name(), "inkling");
}

#[test]
fn templates_match_reference() {
    let fx: Value = serde_json::from_str(include_str!("fixtures/inkling2/templates.json")).unwrap();
    let f = formatter();
    for (name, case) in fx["cases"].as_object().unwrap() {
        let got = f.prepare(&case["request"]).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(got.prompt, case["prompt"].as_str().unwrap(), "{name}");
        assert_eq!(got.generation_prompt, "", "{name}");
    }
}

fn strip_stop(raw: &str) -> &str {
    raw.strip_suffix("<|content_model_end_sampling|>").unwrap_or(raw)
}

#[test]
fn generations_parse_like_reference() {
    let fx: Value = serde_json::from_str(include_str!("fixtures/inkling2/chat_toolcalls.json")).unwrap();
    let f = formatter();
    for (name, case) in fx["cases"].as_object().unwrap() {
        let prepared = f.prepare(&case["request"]).unwrap();
        assert_eq!(prepared.prompt, case["rendered_prompt"].as_str().unwrap(), "{name} prompt");
        let want = &case["chat"]["choices"][0]["message"];
        let raw = case["raw_text"].as_str().unwrap();
        for text in [raw, strip_stop(raw)] {
            let mut p = prepared.new_parser();
            p.push(text);
            p.finish();
            let m: ParsedMessage = p.into_message();
            assert_eq!(m.reasoning_content, want["reasoning_content"].as_str().unwrap_or(""), "{name} reasoning");
            assert_eq!(m.content, want["content"].as_str().unwrap_or(""), "{name} content");
            let calls = want["tool_calls"].as_array().cloned().unwrap_or_default();
            assert_eq!(m.tool_calls.len(), calls.len(), "{name} n calls");
            for (got, w) in m.tool_calls.iter().zip(&calls) {
                assert_eq!(got.name, w["function"]["name"].as_str().unwrap(), "{name}");
                assert_eq!(got.arguments, w["function"]["arguments"].as_str().unwrap(), "{name}");
            }
        }
    }
}
