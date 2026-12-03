//! Rendered prompts and parsed generations recorded from the reference
//! llama-server (`/apply-template`, `/v1/chat/completions`, `/completion`).

use decodrs_chat::{ChatDefaults, ChatFormatter, ParsedMessage};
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

/// The effort line a prompt carries.
fn effort_line(prompt: &str) -> &str {
    let i = prompt.find("Thinking effort level: ").expect("effort line");
    prompt[i..].split("<|end_message|>").next().unwrap()
}

/// Server-side reasoning controls (`--reasoning off`, `--reasoning-effort`)
/// on top of the per-request `reasoning_effort`, which the reference fixtures
/// above already cover. `--reasoning off` means level 0 (`none`): the only
/// off switch this template has.
#[test]
fn server_reasoning_controls() {
    let user = serde_json::json!({"messages": [{"role": "user", "content": "Hi"}]});
    let with = |d: ChatDefaults, req: &Value| ChatFormatter::new(TEMPLATE, "", "<|content_model_end_sampling|>", d).unwrap().prepare(req).unwrap().prompt;
    let off = || {
        let mut d = ChatDefaults::default();
        d.enable_thinking = false;
        d.template_kwargs.insert("enable_thinking".into(), false.into());
        d
    };
    assert_eq!(effort_line(&with(ChatDefaults::default(), &user)), "Thinking effort level: 0.9");
    assert_eq!(effort_line(&with(ChatDefaults::with_reasoning_effort("low"), &user)), "Thinking effort level: 0.2");
    assert_eq!(effort_line(&with(ChatDefaults::with_reasoning_effort("max"), &user)), "Thinking effort level: 0.99");
    assert_eq!(effort_line(&with(off(), &user)), "Thinking effort level: 0");
    // a request's own effort wins over the server's off switch
    let high = serde_json::json!({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "high"});
    assert_eq!(effort_line(&with(off(), &high)), "Thinking effort level: 0.9");
    // and the request can switch thinking off itself
    let kw = serde_json::json!({"messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": {"enable_thinking": false}});
    assert_eq!(effort_line(&with(ChatDefaults::default(), &kw)), "Thinking effort level: 0");
}
