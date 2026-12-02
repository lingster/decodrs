//! Gemma 4: the GGUF chat template (`fixtures/gemma4_chat_template.jinja`,
//! copied from gemma-4-12B-it-Q4_K_M.gguf) rendered through our minijinja
//! engine must equal llama-server `/apply-template` (default server kwargs,
//! i.e. enable_thinking on) byte for byte. Cases in
//! `fixtures/gemma4_apply_template.json` (`{"request", "prompt"}`; the first
//! six from the oracle capture script, the rest from the CPU oracle).

use bonsai_chat::{ChatDefaults, ChatFormat, ChatFormatter};
use serde_json::{json, Value};

const TEMPLATE: &str = include_str!("fixtures/gemma4_chat_template.jinja");

fn formatter() -> ChatFormatter {
    ChatFormatter::new(TEMPLATE, "<bos>", "<eos>", ChatDefaults::default()).unwrap()
}

#[test]
fn gemma4_detected() {
    assert_eq!(formatter().format(), ChatFormat::Gemma4);
    assert_eq!(
        ChatFormat::detect(bonsai_chat::BONSAI_CHAT_TEMPLATE),
        ChatFormat::Qwen35
    );
}

#[test]
fn gemma4_apply_template_matches_oracle() {
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/gemma4_apply_template.json")).unwrap();
    let f = formatter();
    let mut fails = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let ours = f.prepare(&c["request"]);
        match (c.get("prompt").and_then(|p| p.as_str()), ours) {
            (Some(want), Ok(p)) if p.prompt == want => {}
            (Some(want), Ok(p)) => fails.push(format!(
                "case {i}:\n  ours   {:?}\n  oracle {want:?}",
                p.prompt
            )),
            (Some(_), Err(e)) => fails.push(format!("case {i}: we errored: {e}")),
            (None, Ok(p)) => fails.push(format!(
                "case {i}: oracle errored, we rendered {:?}",
                p.prompt
            )),
            (None, Err(_)) => {}
        }
    }
    eprintln!(
        "gemma4 apply-template parity: {}/{}",
        cases.len() - fails.len(),
        cases.len()
    );
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn gemma4_generation_prompts() {
    let f = formatter();
    let user = json!([{"role": "user", "content": "hi"}]);
    let p = f.prepare(&json!({"messages": user})).unwrap();
    assert_eq!(p.generation_prompt, "<|turn>model\n");
    assert_eq!(p.parser.format, ChatFormat::Gemma4);
    assert_eq!(p.parser.generation_prompt, "<|turn>model\n");
    assert!(!p.parser.start_in_reasoning);
    assert!(!p.prompt.starts_with("<bos>"));

    let p = f
        .prepare(&json!({"messages": user, "chat_template_kwargs": {"enable_thinking": false}}))
        .unwrap();
    assert_eq!(
        p.generation_prompt,
        "<|turn>model\n<|channel>thought\n<channel|>"
    );
    assert!(!p.prompt.contains("<|think|>"));

    let p = f
        .prepare(&json!({"messages": user, "reasoning_effort": "none"}))
        .unwrap();
    assert_eq!(
        p.generation_prompt,
        "<|turn>model\n<|channel>thought\n<channel|>"
    );

    let p = f
        .prepare(&json!({"messages": user, "parallel_tool_calls": false}))
        .unwrap();
    assert!(p.parser.single_tool_call);
}
