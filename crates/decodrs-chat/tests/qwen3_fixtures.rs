//! Qwen3-0.6B: rendered prompts and parsed generations recorded from the
//! reference llama-server (`/apply-template`, `/v1/chat/completions`) on
//! `qwen3-0.6b-bf16.gguf` (`--jinja`).

use decodrs_chat::{ChatDefaults, ChatFormatter, ParsedMessage};
use serde_json::Value;

const TEMPLATE: &str = include_str!("fixtures/qwen3/chat_template.jinja");

fn formatter() -> ChatFormatter {
    ChatFormatter::new(TEMPLATE, "<|endoftext|>", "<|im_end|>", ChatDefaults::default()).unwrap()
}

#[test]
fn format_is_selected_from_the_template() {
    assert_eq!(formatter().format().name(), "qwen3");
}

#[test]
fn templates_match_reference() {
    let fx: Value = serde_json::from_str(include_str!("fixtures/qwen3/templates.json")).unwrap();
    let f = formatter();
    eprintln!("format: {}", f.format().name());
    let mut bad = Vec::new();
    for (name, case) in fx["cases"].as_object().unwrap() {
        let got = f.prepare(&case["request"]).unwrap_or_else(|e| panic!("{name}: {e}"));
        if got.prompt != case["prompt"].as_str().unwrap() {
            eprintln!("{name}:\n--- got\n{}\n--- want\n{}", got.prompt, case["prompt"].as_str().unwrap());
            bad.push(name.clone());
        }
    }
    assert!(bad.is_empty(), "renders differ: {bad:?}");
}

#[test]
fn generations_parse_like_reference() {
    let fx: Value = serde_json::from_str(include_str!("fixtures/qwen3/chat_toolcalls.json")).unwrap();
    let f = formatter();
    let mut bad = Vec::new();
    for (name, case) in fx["cases"].as_object().unwrap() {
        let prepared = f.prepare(&case["request"]).unwrap();
        if let Some(p) = case["rendered_prompt"].as_str() {
            if prepared.prompt != p {
                bad.push(format!("{name} prompt"));
            }
        }
        let want = &case["chat"]["choices"][0]["message"];
        let Some(raw) = case["raw_text"].as_str() else { continue };
        let mut p = prepared.new_parser();
        p.push(raw.strip_suffix("<|im_end|>").unwrap_or(raw));
        p.finish();
        let m: ParsedMessage = p.into_message();
        let (wr, wc) = (want["reasoning_content"].as_str().unwrap_or(""), want["content"].as_str().unwrap_or(""));
        if m.reasoning_content != wr || m.content != wc {
            eprintln!("{name}: reasoning {:?} / {:?}\n content {:?} / {:?}", m.reasoning_content, wr, m.content, wc);
            bad.push(format!("{name} message"));
        }
        let calls = want["tool_calls"].as_array().cloned().unwrap_or_default();
        if m.tool_calls.len() != calls.len() || m.tool_calls.iter().zip(&calls).any(|(g, w)| g.name != w["function"]["name"].as_str().unwrap() || g.arguments != w["function"]["arguments"].as_str().unwrap()) {
            eprintln!("{name}: calls {:?} / {calls:?}", m.tool_calls);
            bad.push(format!("{name} calls"));
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}
