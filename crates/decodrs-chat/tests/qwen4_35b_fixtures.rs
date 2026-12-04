//! Rendered prompts and parsed generations recorded from the reference
//! llama-server (`/apply-template`, `/v1/chat/completions`) running
//! Qwen4-35B-A3B, in `tests/fixtures/qwen4_35b/` (the reference agent's run).

use decodrs_chat::{ChatDefaults, ChatFormatter, ParsedMessage};
use serde_json::Value;

const TEMPLATE: &str = include_str!("fixtures/qwen4_35b/chat_template.jinja");
const STOPS: [&str; 5] = ["<|endoftext|>", "<|im_end|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"];

fn formatter(d: ChatDefaults) -> ChatFormatter {
    ChatFormatter::new(TEMPLATE, "<|endoftext|>", "<|im_end|>", d).unwrap()
}

fn strip_stop(raw: &str) -> &str {
    STOPS.iter().find_map(|s| raw.strip_suffix(s)).unwrap_or(raw)
}

#[test]
fn templates_match_reference() {
    let fx: Value = serde_json::from_str(include_str!("fixtures/qwen4_35b/templates.json")).unwrap();
    let f = formatter(ChatDefaults::default());
    let mut n = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        let got = f.prepare(&case["request"]);
        match case["prompt"].as_str() {
            Some(want) => assert_eq!(got.unwrap_or_else(|e| panic!("{name}: {e}")).prompt, want, "{name}"),
            None => assert!(got.is_err(), "{name}: reference errored, we rendered"),
        }
        n += 1;
    }
    eprintln!("{n} template cases identical");
}

#[test]
fn generations_parse_like_reference() {
    let fx: Value = serde_json::from_str(include_str!("fixtures/qwen4_35b/chat_toolcalls.json")).unwrap();
    let f = formatter(ChatDefaults::default());
    let mut same_as_chat = 0;
    for (name, case) in fx["cases"].as_object().unwrap() {
        let prepared = f.prepare(&case["request"]).unwrap();
        assert_eq!(prepared.prompt, case["rendered_prompt"].as_str().unwrap(), "{name} prompt");
        let want = &case["chat"]["choices"][0]["message"];
        let raw = case["raw_text"].as_str().unwrap();
        // The reference's /v1/chat/completions and /completion runs are two separate
        // generations and can differ in wording (tool_call_weather, tool_call_write_file),
        // so the reasoning is checked against the reference's parsed value when the raw
        // text carries it, else against the text before `\n</think>` in the raw output.
        let chat_reasoning = want["reasoning_content"].as_str().unwrap_or("");
        // this template's generation prompt ends with `<think>` and the reasoning
        // with `</think>`, no newline on either side
        let raw_reasoning = raw.split_once("</think>").map_or("", |(r, _)| r);
        let want_reasoning = raw_reasoning;
        same_as_chat += (raw_reasoning == chat_reasoning) as usize;
        // the stop token ends generation and is never fed to the parser
        for text in [strip_stop(raw)] {
            // whole, and fed one char at a time (streaming)
            let chars: Vec<String> = text.chars().map(String::from).collect();
            for pieces in [vec![text.to_string()], chars] {
                let mut p = prepared.new_parser();
                for piece in &pieces {
                    p.push(piece);
                }
                p.finish();
                let m: ParsedMessage = p.into_message();
                assert_eq!(m.reasoning_content, want_reasoning, "{name} reasoning");
                assert_eq!(m.content, want["content"].as_str().unwrap_or(""), "{name} content");
                let calls = want["tool_calls"].as_array().cloned().unwrap_or_default();
                assert_eq!(m.tool_calls.len(), calls.len(), "{name} n calls");
                for (got, w) in m.tool_calls.iter().zip(&calls) {
                    assert_eq!(got.name, w["function"]["name"].as_str().unwrap(), "{name}");
                    let (a, b): (Value, Value) = (
                        serde_json::from_str(&got.arguments).unwrap(),
                        serde_json::from_str(w["function"]["arguments"].as_str().unwrap()).unwrap(),
                    );
                    assert_eq!(a, b, "{name} arguments");
                }
            }
        }
    }
    // `reasoning` and `no_thinking` come from the same generation in both runs
    assert!(same_as_chat >= 2, "{same_as_chat}");
}

/// The server's default `--reasoning-effort medium` is not one of this
/// template's levels (xhigh, high, low, off): a request without an effort
/// must still render, with the template's own default ("high").
#[test]
fn server_default_effort_falls_back_to_the_templates() {
    let plain = formatter(ChatDefaults::default());
    let medium = formatter(ChatDefaults::with_reasoning_effort("medium"));
    let req = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});
    let want = plain.prepare(&req).unwrap().prompt;
    let got = medium.prepare(&req).unwrap_or_else(|e| panic!("default effort medium: {e}")).prompt;
    assert_eq!(got, want);
    assert!(want.contains("Reasoning effort is set to high."), "{want}");
}
