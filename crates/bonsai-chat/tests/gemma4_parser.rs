//! Gemma 4 output parser: llama.cpp's own gemma4 cases (tests/test-chat.cpp),
//! real model outputs with the reference server's parsed message
//! (`fixtures/gemma4_outputs.json`, captured from the CPU oracle with
//! `fixtures/capture_gemma4_outputs.py`), and streaming invariance under every
//! split of the byte stream.

use bonsai_chat::{
    ChatDefaults, ChatFormat, ChatFormatter, Delta, OutputParser, ParsedMessage, ParserConfig,
    ToolCall, ToolSpec, Utf8Decoder,
};
use serde_json::Value;

const GP: &str = "<|turn>model\n";

fn cfg(gp: &str, tools: &[&str], extract: bool) -> ParserConfig {
    ParserConfig {
        extract_reasoning: extract,
        parse_tool_calls: !tools.is_empty(),
        tools: tools
            .iter()
            .map(|n| ToolSpec {
                name: n.to_string(),
                ..Default::default()
            })
            .collect(),
        format: ChatFormat::Gemma4,
        generation_prompt: gp.to_string(),
        ..Default::default()
    }
}

fn msg(reasoning: &str, content: &str, calls: &[(&str, &str)]) -> ParsedMessage {
    ParsedMessage {
        reasoning_content: reasoning.into(),
        content: content.into(),
        tool_calls: calls
            .iter()
            .enumerate()
            .map(|(i, (n, a))| ToolCall {
                id: format!("call_{}", i + 1),
                name: n.to_string(),
                arguments: a.to_string(),
            })
            .collect(),
    }
}

fn apply(deltas: &[Delta], m: &mut ParsedMessage) {
    for d in deltas {
        match d {
            Delta::Reasoning(s) => m.reasoning_content.push_str(s),
            Delta::Content(s) => m.content.push_str(s),
            Delta::ToolCallBegin { index, id, name } => {
                assert_eq!(*index, m.tool_calls.len());
                m.tool_calls.push(ToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    arguments: String::new(),
                });
            }
            Delta::ToolCallArgs { index, text } => m.tool_calls[*index].arguments.push_str(text),
        }
    }
}

fn no_markup(deltas: &[Delta], c: &ParserConfig) {
    if !c.extract_reasoning {
        return;
    }
    let tags: &[&str] = if c.parse_tool_calls {
        &[
            "<|channel>",
            "<channel|>",
            "<|tool_call>",
            "<tool_call|>",
            "<|\"|>",
            "<|turn>",
        ]
    } else {
        &["<|channel>", "<channel|>", "<|turn>"]
    };
    for d in deltas {
        if let Delta::Reasoning(s) | Delta::Content(s) = d {
            for tag in tags {
                assert!(!s.contains(tag), "{tag:?} leaked in {d:?}");
            }
        }
    }
}

fn stream(c: &ParserConfig, chunks: &[&[u8]]) -> ParsedMessage {
    let mut p = OutputParser::new(c.clone()).with_id_prefix("call_");
    let mut dec = Utf8Decoder::new();
    let mut rebuilt = ParsedMessage::default();
    for ch in chunks {
        let d = p.push(&dec.push(ch));
        no_markup(&d, c);
        apply(&d, &mut rebuilt);
    }
    let mut d = p.push(&dec.finish());
    d.extend(p.finish());
    no_markup(&d, c);
    apply(&d, &mut rebuilt);
    assert_eq!(&rebuilt, p.message(), "deltas must add up to the message");
    rebuilt
}

/// One-shot == every 2-way byte split == token-sized pieces == byte by byte.
fn check(c: &ParserConfig, text: &str, want: &ParsedMessage) {
    let mut p = OutputParser::new(c.clone()).with_id_prefix("call_");
    p.push(text);
    p.finish();
    assert_eq!(p.message(), want, "one-shot: {text:?}");
    let b = text.as_bytes();
    for i in 0..=b.len() {
        assert_eq!(
            &stream(c, &[&b[..i], &b[i..]]),
            want,
            "split at {i}: {text:?}"
        );
    }
    let bytes: Vec<&[u8]> = b.chunks(1).collect();
    assert_eq!(&stream(c, &bytes), want, "byte by byte: {text:?}");
}

#[test]
fn llama_cpp_cases_no_tools() {
    let c = cfg(GP, &[], true);
    check(&c, "Hello, world!", &msg("", "Hello, world!", &[]));
    check(
        &c,
        "<|channel>thought\nI'm\nthinking<channel|>Hello, world!\nWhat's up?",
        &msg("I'm\nthinking", "Hello, world!\nWhat's up?", &[]),
    );
    check(
        &c,
        "<|channel>thought<channel|>Hello, world!\nWhat's up?",
        &msg("", "Hello, world!\nWhat's up?", &[]),
    );
    // edge cases: trailing empty thought blocks / stray <channel|>, doubled <|channel>
    for t in [
        "<|channel>thought\n<channel|>Hello, world!\nWhat's up?<channel|>",
        "<|channel>thought\n<channel|>Hello, world!\nWhat's up?<|channel>thought\n<channel|>",
        "<|channel>thought\n<channel|>Hello, world!\nWhat's up?<|channel>thought\n<channel|><channel|>",
        "<|channel><|channel>thought\n<channel|>Hello, world!\nWhat's up?",
    ] {
        check(&c, t, &msg("", "Hello, world!\nWhat's up?", &[]));
    }
    // reasoning_format = none: the thought block stays in content verbatim
    let t = "<|channel>thought\nI'm\nthinking<channel|>Hello, world!\nWhat's up?";
    check(&cfg(GP, &[], false), t, &msg("", t, &[]));
    // a stray <channel|> ends the message (the rest is ignored)
    check(&c, "a<channel|>b", &msg("", "a", &[]));
    // without tools, tool-call markup is plain content
    check(
        &c,
        "x<|tool_call>call:f{}<tool_call|>",
        &msg("", "x<|tool_call>call:f{}<tool_call|>", &[]),
    );
    // unterminated thought (max_tokens): everything so far is reasoning
    check(
        &c,
        "<|channel>thought\n  step 1\n",
        &msg("step 1\n", "", &[]),
    );
}

#[test]
fn llama_cpp_cases_continuation() {
    // continue_final_message = reasoning_content: prefill "I'm"
    let c = cfg("<|channel>thought\nI'm", &[], true);
    check(
        &c,
        " thinking<channel|>Hello, world!\nWhat's up?",
        &msg("I'm thinking", "Hello, world!\nWhat's up?", &[]),
    );
    // continue_final_message = content: prefill reasoning + "Hello, "
    let c = cfg(
        "<|channel>thought\nI'm thinking<channel|>Hello, ",
        &[],
        true,
    );
    check(
        &c,
        "world!\nWhat's up?",
        &msg("I'm thinking", "Hello, world!\nWhat's up?", &[]),
    );
    // thinking disabled: the generation prompt closes an empty thought
    let c = cfg("<|turn>model\n<|channel>thought\n<channel|>", &[], true);
    check(&c, "Hi there", &msg("", "Hi there", &[]));
    // after a tool response with thinking on, the model starts inside a thought
    let c = cfg("<|channel>thought\n", &["get_weather"], true);
    check(&c, "ok<channel|>It is 21C.", &msg("ok", "It is 21C.", &[]));
}

#[test]
fn llama_cpp_cases_tools() {
    let tools = [
        "get_time",
        "get_weather",
        "empty_args",
        "special_function",
        "amount",
        "toggle",
        "set_nullable",
        "todo_list",
        "set_config",
    ];
    let c = cfg(GP, &tools, true);
    for (text, name, args) in [
        ("<|tool_call>call:get_time{city:<|\"|>London<|\"|>}<tool_call|>", "get_time", r#"{"city":"London"}"#),
        ("<|tool_call>call:get_time{city:<|\"|>San Francisco<|\"|>}<tool_call|>", "get_time", r#"{"city":"San Francisco"}"#),
        ("<|tool_call>call:empty_args{}<tool_call|>", "empty_args", "{}"),
        ("<|tool_call>call:special_function{arg1:42}<tool_call|>", "special_function", r#"{"arg1":42}"#),
        ("<|tool_call>call:special_function{arg1:-7}<tool_call|>", "special_function", r#"{"arg1":-7}"#),
        ("<|tool_call>call:amount{orig:3.14}<tool_call|>", "amount", r#"{"orig":3.14}"#),
        ("<|tool_call>call:amount{orig:1.5e10}<tool_call|>", "amount", r#"{"orig":1.5e10}"#),
        ("<|tool_call>call:toggle{enabled:true}<tool_call|>", "toggle", r#"{"enabled":true}"#),
        ("<|tool_call>call:toggle{enabled:false}<tool_call|>", "toggle", r#"{"enabled":false}"#),
        ("<|tool_call>call:set_nullable{value:null}<tool_call|>", "set_nullable", r#"{"value":null}"#),
        ("<|tool_call>call:todo_list{todos:[<|\"|>buy milk<|\"|>,<|\"|>walk dog<|\"|>]}<tool_call|>", "todo_list", r#"{"todos":["buy milk","walk dog"]}"#),
        ("<|tool_call>call:set_config{config:{theme:<|\"|>dark<|\"|>,count:3}}<tool_call|>", "set_config", r#"{"config":{"theme":"dark","count":3}}"#),
        ("<|tool_call>call:todo_list{todos:[]}<tool_call|>", "todo_list", r#"{"todos":[]}"#),
        ("<|tool_call>call:set_config{config:{}}<tool_call|>", "set_config", r#"{"config":{}}"#),
        // whitespace where the grammar allows it, JSON escaping of strings / keys
        ("<|tool_call>call:set_config{ config: { a b:<|\"|>q\"\\\n\t<|\"|>,c: [ 1, 2 ] } }<tool_call|>", "set_config", "{\"config\":{\"a b\":\"q\\\"\\\\\\n\\t\",\"c\":[1,2]}}"),
    ] {
        check(&c, text, &msg("", "", &[(name, args)]));
    }
    check(
        &c,
        "Hello, world!\nWhat's up?<|tool_call>call:get_time{city:<|\"|>Paris<|\"|>}<tool_call|>",
        &msg(
            "",
            "Hello, world!\nWhat's up?",
            &[("get_time", r#"{"city":"Paris"}"#)],
        ),
    );
    let two = "<|tool_call>call:get_time{city:<|\"|>London<|\"|>}<tool_call|><|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>";
    check(
        &c,
        two,
        &msg(
            "",
            "",
            &[
                ("get_time", r#"{"city":"London"}"#),
                ("get_weather", r#"{"city":"Paris"}"#),
            ],
        ),
    );
    // parallel_tool_calls = false: only the first call
    let mut single = c.clone();
    single.single_tool_call = true;
    check(
        &single,
        two,
        &msg("", "", &[("get_time", r#"{"city":"London"}"#)]),
    );
    // reasoning, then a call; text after the calls is ignored
    check(
        &c,
        "<|channel>thought\nneed time<channel|><|tool_call>call:get_time{city:<|\"|>Oslo<|\"|>}<tool_call|>trailing",
        &msg("need time", "", &[("get_time", r#"{"city":"Oslo"}"#)]),
    );
    // a stray <channel|> skips everything up to the next tool call
    check(
        &c,
        "a<channel|>dropped<|tool_call>call:toggle{enabled:true}<tool_call|>",
        &msg("", "a", &[("toggle", r#"{"enabled":true}"#)]),
    );
    // undeclared tool: no call, the markup is not content either
    check(
        &c,
        "x<|tool_call>call:nope{}<tool_call|>",
        &msg("", "x", &[]),
    );
}

/// Real model outputs (greedy, CPU oracle) with the oracle's parsed message,
/// non-streamed and streamed. Requests are re-prepared through our
/// ChatFormatter so the generation prompt / tool list come from our side.
#[test]
fn oracle_outputs() {
    let v: Value = serde_json::from_str(include_str!("fixtures/gemma4_outputs.json")).unwrap();
    let f = ChatFormatter::new(
        include_str!("fixtures/gemma4_chat_template.jinja"),
        "<bos>",
        "<eos>",
        ChatDefaults::default(),
    )
    .unwrap();
    let mut n = 0;
    for (name, case) in v.as_object().unwrap() {
        let prepared = f.prepare(&case["request"]).unwrap();
        assert_eq!(
            prepared.prompt,
            case["prompt"].as_str().unwrap(),
            "{name}: prompt"
        );
        let raw = case["raw"].as_str().unwrap();
        let m = &case["message"];
        let want_calls: Vec<(String, String)> = m["tool_calls"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|t| {
                        (
                            t["function"]["name"].as_str().unwrap().to_string(),
                            t["function"]["arguments"].as_str().unwrap().to_string(),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        let calls: Vec<(&str, &str)> = want_calls
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        let want = msg(
            m["reasoning_content"].as_str().unwrap_or(""),
            m["content"].as_str().unwrap_or(""),
            &calls,
        );
        let c = prepared.parser.clone();
        assert_eq!(c.format, ChatFormat::Gemma4);
        check(&c, raw, &want);
        // streamed (same greedy generation, cache_prompt off): the oracle's
        // deltas concatenate to the same message our parser produces
        let mut streamed = ParsedMessage::default();
        for d in case["stream_deltas"].as_array().unwrap() {
            if let Some(s) = d.get("content").and_then(|x| x.as_str()) {
                streamed.content.push_str(s);
            }
            if let Some(s) = d.get("reasoning_content").and_then(|x| x.as_str()) {
                streamed.reasoning_content.push_str(s);
            }
            for t in d
                .get("tool_calls")
                .and_then(|x| x.as_array())
                .into_iter()
                .flatten()
            {
                let i = t["index"].as_u64().unwrap() as usize;
                if i == streamed.tool_calls.len() {
                    streamed.tool_calls.push(ToolCall {
                        id: format!("call_{}", i + 1),
                        ..Default::default()
                    });
                }
                let tc = &mut streamed.tool_calls[i];
                if let Some(n) = t["function"].get("name").and_then(|x| x.as_str()) {
                    tc.name.push_str(n);
                }
                if let Some(a) = t["function"].get("arguments").and_then(|x| x.as_str()) {
                    tc.arguments.push_str(a);
                }
            }
        }
        assert_eq!(streamed, want, "{name}: oracle stream");
        n += 1;
    }
    assert!(n >= 8, "only {n} cases");
}

#[test]
fn greedy_fixture_content() {
    // greedy.json "chat" case: raw /completion text of a no-BOS prompt
    let c = cfg(GP, &[], true);
    check(
        &c,
        "<|channel>thought.<channel|>The capital of France is **Paris**.",
        &msg(".", "The capital of France is **Paris**.", &[]),
    );
}
