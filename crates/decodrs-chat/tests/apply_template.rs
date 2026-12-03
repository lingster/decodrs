//! Byte-for-byte parity with llama-server `/apply-template`
//! (`--jinja --reasoning-effort medium`). Fixtures were captured from the
//! reference server with `tests/fixtures/capture_apply_template.py`.

use decodrs_chat::{
    ChatDefaults, ChatFormatter, DECODRS_BOS_TOKEN, DECODRS_CHAT_TEMPLATE, DECODRS_EOS_TOKEN,
};
use serde_json::Value;

fn formatter() -> ChatFormatter {
    ChatFormatter::new(
        DECODRS_CHAT_TEMPLATE,
        DECODRS_BOS_TOKEN,
        DECODRS_EOS_TOKEN,
        ChatDefaults::with_reasoning_effort("medium"),
    )
    .unwrap()
}

fn first_diff(a: &str, b: &str) -> String {
    let pos = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
    let lo = pos.saturating_sub(40);
    let ctx = |s: &str| {
        s.get(lo..(pos + 40).min(s.len()))
            .unwrap_or("<non-utf8 boundary>")
            .to_string()
    };
    format!(
        "at byte {pos}:\n  ours:   {:?}\n  oracle: {:?}",
        ctx(a),
        ctx(b)
    )
}

#[test]
fn apply_template_matches_oracle() {
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("fixtures/apply_template_cases.json")).unwrap();
    let f = formatter();
    let mut failures = Vec::new();
    let mut matched = 0;
    for case in &cases {
        let name = case["name"].as_str().unwrap();
        let req = &case["request"];
        let ours = f.prepare(req);
        match (case.get("prompt").and_then(|p| p.as_str()), ours) {
            (Some(expected), Ok(p)) if p.prompt == expected => matched += 1,
            (Some(expected), Ok(p)) => {
                failures.push(format!("{name}: {}", first_diff(&p.prompt, expected)))
            }
            (Some(_), Err(e)) => failures.push(format!("{name}: we errored: {e}")),
            (None, Ok(_)) => failures.push(format!("{name}: oracle errored but we rendered")),
            (None, Err(_)) => matched += 1,
        }
    }
    eprintln!("apply-template parity: {matched}/{} identical", cases.len());
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn generation_prompt_and_reasoning_start() {
    let f = formatter();
    let p = f
        .prepare(&serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}))
        .unwrap();
    assert_eq!(p.generation_prompt, "<|im_start|>assistant\n<think>\n");
    assert!(p.parser.start_in_reasoning);
    assert!(!p.parser.parse_tool_calls);

    let p = f
        .prepare(&serde_json::json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"}))
        .unwrap();
    assert_eq!(
        p.generation_prompt,
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    assert!(!p.parser.start_in_reasoning);

    let p = f
        .prepare(&serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "bash", "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}, "timeout": {"type": "number"},
                               "mode": {"enum": ["a", "b"]}, "opt": {"type": ["integer", "null"]}}}}}]
        }))
        .unwrap();
    assert!(p.parser.parse_tool_calls);
    assert_eq!(p.parser.tools[0].string_params, vec!["command", "mode"]);
    assert_eq!(p.parser.tools[0].other_params, vec!["timeout", "opt"]);
}

#[test]
fn template_errors_are_reported() {
    let f = formatter();
    let e = f
        .prepare(&serde_json::json!({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "high"}))
        .unwrap_err();
    assert!(e.0.contains("Unexpected reasoning effort high"), "{e}");
    let e = f
        .prepare(&serde_json::json!({"messages": [{"role": "system", "content": "x"}]}))
        .unwrap_err();
    assert!(e.0.contains("No user query found"), "{e}");
    let e = f.prepare(&serde_json::json!({})).unwrap_err();
    assert!(e.0.contains("'messages' is required"));
}
