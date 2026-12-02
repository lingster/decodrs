//! Output parser: one-shot results, and streaming invariance under every
//! possible split of the byte stream (no markup may leak into deltas).

use bonsai_chat::{
    Delta, OutputParser, ParsedMessage, ParserConfig, ToolCall, ToolSpec, Utf8Decoder,
};

fn tools_cfg() -> ParserConfig {
    ParserConfig {
        start_in_reasoning: true,
        extract_reasoning: true,
        parse_tool_calls: true,
        tools: vec![
            ToolSpec {
                name: "bash".into(),
                string_params: vec!["command".into(), "description".into()],
                other_params: vec!["timeout".into(), "env".into(), "flags".into()],
            },
            ToolSpec {
                name: "get_weather".into(),
                string_params: vec!["city".into()],
                other_params: vec!["days".into()],
            },
            ToolSpec {
                name: "now".into(),
                string_params: vec![],
                other_params: vec![],
            },
        ],
        ..Default::default()
    }
}

fn plain_cfg() -> ParserConfig {
    ParserConfig {
        start_in_reasoning: true,
        extract_reasoning: true,
        parse_tool_calls: false,
        tools: vec![],
        ..Default::default()
    }
}

fn parse(cfg: ParserConfig, text: &str) -> ParsedMessage {
    let mut p = OutputParser::new(cfg).with_id_prefix("call_");
    p.push(text);
    p.finish();
    p.into_message()
}

fn tc(id: &str, name: &str, args: &str) -> ToolCall {
    ToolCall {
        id: id.into(),
        name: name.into(),
        arguments: args.into(),
    }
}

/// Rebuild a message from deltas only.
fn apply(deltas: &[Delta], m: &mut ParsedMessage) {
    for d in deltas {
        match d {
            Delta::Reasoning(s) => m.reasoning_content.push_str(s),
            Delta::Content(s) => m.content.push_str(s),
            Delta::ToolCallBegin { index, id, name } => {
                assert_eq!(
                    *index,
                    m.tool_calls.len(),
                    "tool call indexes must be sequential"
                );
                m.tool_calls.push(tc(id, name, ""));
            }
            Delta::ToolCallArgs { index, text } => m.tool_calls[*index].arguments.push_str(text),
        }
    }
}

fn assert_no_markup(deltas: &[Delta]) {
    for d in deltas {
        if let Delta::Reasoning(s) | Delta::Content(s) = d {
            for tag in [
                "</think>",
                "<tool_call",
                "</tool_call>",
                "<function=",
                "<parameter=",
                "</parameter>",
            ] {
                assert!(!s.contains(tag), "markup {tag:?} leaked in delta {d:?}");
            }
        }
    }
}

/// Feed `chunks` (byte slices, possibly splitting UTF-8) and check invariants.
fn stream(cfg: &ParserConfig, chunks: &[&[u8]], check_markup: bool) -> ParsedMessage {
    let mut p = OutputParser::new(cfg.clone()).with_id_prefix("call_");
    let mut dec = Utf8Decoder::new();
    let mut rebuilt = ParsedMessage::default();
    for c in chunks {
        let text = dec.push(c);
        let d = p.push(&text);
        if check_markup {
            assert_no_markup(&d);
        }
        apply(&d, &mut rebuilt);
    }
    let text = dec.finish();
    let mut d = p.push(&text);
    d.extend(p.finish());
    if check_markup {
        assert_no_markup(&d);
    }
    apply(&d, &mut rebuilt);
    assert_eq!(
        &rebuilt,
        p.message(),
        "deltas must add up to the final message"
    );
    rebuilt
}

/// One-shot == every 2-way split == every 3-way split (short inputs) == byte-by-byte.
fn check_all_splits(cfg: &ParserConfig, text: &str, expected: &ParsedMessage, check_markup: bool) {
    assert_eq!(&parse(cfg.clone(), text), expected, "one-shot parse");
    let b = text.as_bytes();
    for i in 0..=b.len() {
        let got = stream(cfg, &[&b[..i], &b[i..]], check_markup);
        assert_eq!(&got, expected, "split at byte {i}");
    }
    if b.len() <= 260 {
        for i in 0..=b.len() {
            for j in i..=b.len() {
                let got = stream(cfg, &[&b[..i], &b[i..j], &b[j..]], check_markup);
                assert_eq!(&got, expected, "split at bytes {i},{j}");
            }
        }
    }
    let bytes: Vec<&[u8]> = b.chunks(1).collect();
    assert_eq!(&stream(cfg, &bytes, check_markup), expected, "byte by byte");
}

#[test]
fn reasoning_then_content() {
    let text = "The user greets me. I should reply <b>politely</b>.\n</think>\n\nHello! 👋 How can I help?";
    let exp = ParsedMessage {
        reasoning_content: "The user greets me. I should reply <b>politely</b>.\n".into(),
        content: "Hello! 👋 How can I help?".into(),
        tool_calls: vec![],
    };
    check_all_splits(&plain_cfg(), text, &exp, true);
    check_all_splits(&tools_cfg(), text, &exp, true);
}

#[test]
fn oracle_sample_tool_call() {
    // Reconstructed from a real llama-server stream for this model: reasoning
    // deltas ending in "\n", then a bash call with arguments {"command":"ls -la /tmp"}.
    let text = "The user wants me to run a simple shell command using the bash tool.\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\nls -la /tmp\n</parameter>\n</function>\n</tool_call>";
    let exp = ParsedMessage {
        reasoning_content: "The user wants me to run a simple shell command using the bash tool.\n"
            .into(),
        content: String::new(),
        tool_calls: vec![tc("call_1", "bash", r#"{"command":"ls -la /tmp"}"#)],
    };
    check_all_splits(&tools_cfg(), text, &exp, true);

    // Streaming shape: header with "{", then key+value chunks, then "}".
    let mut p = OutputParser::new(tools_cfg()).with_id_prefix("call_");
    let mut deltas = Vec::new();
    let split_at = text.find("ls -la").unwrap() + 3;
    deltas.extend(p.push(&text[..split_at]));
    deltas.extend(p.push(&text[split_at..]));
    deltas.extend(p.finish());
    assert_eq!(
        deltas,
        vec![
            Delta::Reasoning(
                "The user wants me to run a simple shell command using the bash tool.\n".into()
            ),
            Delta::ToolCallBegin {
                index: 0,
                id: "call_1".into(),
                name: "bash".into()
            },
            Delta::ToolCallArgs {
                index: 0,
                text: "{\"command\":\"ls ".into()
            },
            Delta::ToolCallArgs {
                index: 0,
                text: "-la /tmp\"}".into()
            },
        ]
    );
}

#[test]
fn content_then_parallel_tool_calls_mixed_types() {
    let text = concat!(
        "Plan: check weather, then run cmd.\n</think>\n\n",
        "Let me check.\n\n",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nSão Paulo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n",
        "<tool_call>\n<function=bash>\n<parameter=command>\necho \"hi\" > f.txt\ncat f.txt\t# tab\\n\n</parameter>\n",
        "<parameter=timeout>\n1000.5\n</parameter>\n<parameter=env>\n{\"A\": \"b\"}\n</parameter>\n",
        "<parameter=flags>\n[true, false]\n</parameter>\n<parameter=description>\n\n</parameter>\n",
        "<parameter=extra>\nnot json\n</parameter>\n<parameter=n>\n42\n</parameter>\n</function>\n</tool_call>\n",
        "<tool_call>\n<function=now>\n</function>\n</tool_call>"
    );
    let exp = ParsedMessage {
        reasoning_content: "Plan: check weather, then run cmd.\n".into(),
        content: "Let me check.\n\n".into(),
        tool_calls: vec![
            tc("call_1", "get_weather", r#"{"city":"São Paulo","days":3}"#),
            tc(
                "call_2",
                "bash",
                r#"{"command":"echo \"hi\" > f.txt\ncat f.txt\t# tab\\n","timeout":1000.5,"env":{"A": "b"},"flags":[true, false],"description":"","extra":"not json","n":42}"#,
            ),
            tc("call_3", "now", "{}"),
        ],
    };
    check_all_splits(&tools_cfg(), text, &exp, true);
    for t in &exp.tool_calls {
        serde_json::from_str::<serde_json::Value>(&t.arguments)
            .expect("arguments must be valid JSON");
    }
}

#[test]
fn multiline_string_values_keep_inner_newlines() {
    let text = "x\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\n\nline1\n\nline2\n\n\n</parameter>\n</function>\n</tool_call>";
    let exp = ParsedMessage {
        reasoning_content: "x\n".into(),
        content: String::new(),
        tool_calls: vec![tc(
            "call_1",
            "bash",
            r#"{"command":"\nline1\n\nline2\n\n"}"#,
        )],
    };
    check_all_splits(&tools_cfg(), text, &exp, true);
}

#[test]
fn tool_call_without_opener_tag() {
    let text = "r\n</think>\n\n<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>";
    let exp = ParsedMessage {
        reasoning_content: "r\n".into(),
        content: String::new(),
        tool_calls: vec![tc("call_1", "bash", r#"{"command":"pwd"}"#)],
    };
    check_all_splits(&tools_cfg(), text, &exp, true);
}

#[test]
fn tool_call_directly_inside_reasoning() {
    // <tool_call> also terminates reasoning (llama.cpp thinking_end_tags).
    let text = "I will call it\n<tool_call>\n<function=now>\n</function>\n</tool_call>";
    let exp = ParsedMessage {
        reasoning_content: "I will call it\n".into(),
        content: String::new(),
        tool_calls: vec![tc("call_1", "now", "{}")],
    };
    check_all_splits(&tools_cfg(), text, &exp, true);
}

#[test]
fn truncated_in_reasoning_stays_reasoning() {
    let exp = ParsedMessage {
        reasoning_content: "The user wants me".into(),
        ..Default::default()
    };
    check_all_splits(&tools_cfg(), "The user wants me", &exp, true);
    // A partial closing tag at the very end is flushed as text at finish.
    let exp = ParsedMessage {
        reasoning_content: "abc </thi".into(),
        ..Default::default()
    };
    assert_eq!(parse(tools_cfg(), "abc </thi"), exp);
}

#[test]
fn truncated_mid_tool_call_closes_arguments() {
    let text = "r</think><tool_call>\n<function=bash>\n<parameter=command>\nls -l";
    let exp = ParsedMessage {
        reasoning_content: "r".into(),
        content: String::new(),
        tool_calls: vec![tc("call_1", "bash", r#"{"command":"ls -l"}"#)],
    };
    check_all_splits(&tools_cfg(), text, &exp, true);
}

#[test]
fn malformed_tool_markup_falls_back_to_content() {
    let text = "r</think>Use <tool_call> like this: <tool_call>oops</tool_call> ok";
    let exp = ParsedMessage {
        reasoning_content: "r".into(),
        content: "Use <tool_call> like this: <tool_call>oops</tool_call> ok".into(),
        tool_calls: vec![],
    };
    check_all_splits(&tools_cfg(), text, &exp, false);
    // Unknown "<function" in code is plain content.
    let text = "r</think>#include <functional>\nint main();";
    let exp = ParsedMessage {
        reasoning_content: "r".into(),
        content: "#include <functional>\nint main();".into(),
        tool_calls: vec![],
    };
    check_all_splits(&tools_cfg(), text, &exp, true);
}

#[test]
fn without_tools_markup_is_content() {
    let text = "r\n</think>\n\n<tool_call>\n<function=bash>\n</function>\n</tool_call>";
    let exp = ParsedMessage {
        reasoning_content: "r\n".into(),
        content: "<tool_call>\n<function=bash>\n</function>\n</tool_call>".into(),
        tool_calls: vec![],
    };
    check_all_splits(&plain_cfg(), text, &exp, false);
}

#[test]
fn json_style_tool_call_is_accepted() {
    let text = "r</think>\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>";
    let exp = ParsedMessage {
        reasoning_content: "r".into(),
        content: String::new(),
        tool_calls: vec![tc("call_1", "bash", r#"{"command":"ls"}"#)],
    };
    check_all_splits(&tools_cfg(), text, &exp, true);
}

#[test]
fn thinking_disabled_starts_in_content() {
    let mut cfg = tools_cfg();
    cfg.start_in_reasoning = false;
    let text = "\n\n  Hi there </think> not special\n";
    let exp = ParsedMessage {
        content: "Hi there </think> not special\n".into(),
        ..Default::default()
    };
    check_all_splits(&cfg, text, &exp, false);
}

#[test]
fn trailing_text_after_tool_calls_is_content() {
    let text = "r</think><tool_call>\n<function=now>\n</function>\n</tool_call>\nDone.";
    let exp = ParsedMessage {
        reasoning_content: "r".into(),
        content: "Done.".into(),
        tool_calls: vec![tc("call_1", "now", "{}")],
    };
    check_all_splits(&tools_cfg(), text, &exp, true);
}

#[test]
fn oracle_sample_content_then_tool_call() {
    // Reconstructed from a second real llama-server stream: content "Checking.\n\n"
    // (trailing whitespace kept), then get_weather with a string and an integer arg.
    let text = "So first I should write \"Checking.\", and then call the tool.\n</think>\n\nChecking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
    let exp = ParsedMessage {
        reasoning_content: "So first I should write \"Checking.\", and then call the tool.\n"
            .into(),
        content: "Checking.\n\n".into(),
        tool_calls: vec![tc("call_1", "get_weather", r#"{"city":"Paris","days":3}"#)],
    };
    check_all_splits(&tools_cfg(), text, &exp, true);
}
