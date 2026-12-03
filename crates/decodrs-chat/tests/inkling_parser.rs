//! Inkling 2 output parser: one-shot results and streaming invariance under
//! every split of the text (no marker may leak into a delta).

use decodrs_chat::{
    Delta, InklingParser, MessageParser, ParseStart, ParsedMessage, ParserConfig, ToolCall,
};

fn cfg(tools: bool, extract: bool) -> ParserConfig {
    ParserConfig {
        start_in_reasoning: false,
        extract_reasoning: extract,
        parse_tool_calls: tools,
        tools: vec![],
    }
}

fn parser(c: ParserConfig, start: ParseStart) -> InklingParser {
    InklingParser::new(c, start).with_id_prefix("call_")
}

fn parse(c: ParserConfig, start: ParseStart, text: &str) -> ParsedMessage {
    let mut p = parser(c, start);
    p.push(text);
    p.finish();
    Box::new(p).into_message()
}

fn tc(n: usize, name: &str, args: &str) -> ToolCall {
    ToolCall { id: format!("call_{n}"), name: name.into(), arguments: args.into() }
}

fn apply(deltas: &[Delta], m: &mut ParsedMessage) {
    for d in deltas {
        match d {
            Delta::Reasoning(s) => m.reasoning_content.push_str(s),
            Delta::Content(s) => m.content.push_str(s),
            Delta::ToolCallBegin { id, name, .. } => m.tool_calls.push(ToolCall {
                id: id.clone(),
                name: name.clone(),
                arguments: String::new(),
            }),
            Delta::ToolCallArgs { text, .. } => m.tool_calls.last_mut().unwrap().arguments.push_str(text),
        }
    }
}

/// Stream `text` cut at `cuts` (char boundaries) and rebuild the message from deltas.
fn stream(c: &ParserConfig, start: ParseStart, text: &str, cuts: &[usize]) -> ParsedMessage {
    let mut p = parser(c.clone(), start);
    let mut m = ParsedMessage::default();
    let mut prev = 0;
    for &cut in cuts.iter().chain(std::iter::once(&text.len())) {
        apply(&p.push(&text[prev..cut]), &mut m);
        prev = cut;
    }
    apply(&p.finish(), &mut m);
    assert_eq!(&m, p.message(), "deltas disagree with message");
    m
}

fn check_all_splits(c: ParserConfig, start: ParseStart, text: &str) -> ParsedMessage {
    let want = parse(c.clone(), start, text);
    let bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).chain([text.len()]).collect();
    for &i in &bounds {
        assert_eq!(stream(&c, start, text, &[i]), want, "split at {i}");
    }
    for w in bounds.windows(2) {
        assert_eq!(stream(&c, start, text, &[w[0], w[1]]), want);
    }
    assert_eq!(stream(&c, start, text, &bounds), want, "char by char");
    want
}

const THINK_TEXT: &str = "<|message_model|><|content_thinking|>Let me think.<|end_message|><|message_model|><|content_text|>Hello!<|end_message|>";
const CALL: &str = "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Par\\\"is\",\"days\":3,\"o\":{\"a\":[1,2]}}}<|end_message|>";

#[test]
fn reasoning_and_text() {
    let m = check_all_splits(cfg(false, true), ParseStart::Auto, THINK_TEXT);
    assert_eq!(m.reasoning_content, "Let me think.");
    assert_eq!(m.content, "Hello!");
    assert!(m.tool_calls.is_empty());
}

#[test]
fn text_only() {
    let m = check_all_splits(cfg(false, true), ParseStart::Auto, "<|message_model|><|content_text|>Hi there<|end_message|>");
    assert_eq!((m.reasoning_content.as_str(), m.content.as_str()), ("", "Hi there"));
}

#[test]
fn single_tool_call_after_reasoning_and_text() {
    let text = format!("{THINK_TEXT}{CALL}");
    let m = check_all_splits(cfg(true, true), ParseStart::Auto, &text);
    assert_eq!(m.reasoning_content, "Let me think.");
    assert_eq!(m.content, "Hello!");
    assert_eq!(
        m.tool_calls,
        vec![tc(1, "get_weather", "{\"city\":\"Par\\\"is\",\"days\":3,\"o\":{\"a\":[1,2]}}")]
    );
}

#[test]
fn parallel_tool_calls() {
    let two = "<|message_model|>a<|content_invoke_tool_json|>{\"name\":\"a\",\"args\":{}}<|end_message|><|message_model|>b<|content_invoke_tool_json|>{\"name\":\"b\",\"args\":{\"x\":\"}\"}}<|end_message|>";
    let m = check_all_splits(cfg(true, true), ParseStart::Auto, two);
    assert_eq!(m.tool_calls, vec![tc(1, "a", "{}"), tc(2, "b", "{\"x\":\"}\"}")]);
    assert_eq!(m.content, "");
}

#[test]
fn name_taken_from_json_not_header() {
    let t = "<|message_model|><|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls\"}}<|end_message|>";
    let m = check_all_splits(cfg(true, true), ParseStart::Auto, t);
    assert_eq!(m.tool_calls, vec![tc(1, "bash", "{\"command\":\"ls\"}")]);
}

#[test]
fn tool_call_without_declared_tools_stays_content() {
    let m = check_all_splits(cfg(false, true), ParseStart::Auto, CALL);
    assert!(m.tool_calls.is_empty());
    assert!(m.content.contains("\"city\""), "{m:?}");
}

#[test]
fn reasoning_not_extracted_stays_in_content() {
    let m = check_all_splits(cfg(false, false), ParseStart::Auto, THINK_TEXT);
    assert_eq!(m.reasoning_content, "");
    assert_eq!(m.content, "<|content_thinking|>Let me think.<|end_message|>Hello!");
}

#[test]
fn whitespace_only_reasoning_is_dropped() {
    let t = "<|message_model|><|content_thinking|>\n \n<|end_message|><|message_model|><|content_text|>ok<|end_message|>";
    let m = check_all_splits(cfg(false, true), ParseStart::Auto, t);
    assert_eq!((m.reasoning_content.as_str(), m.content.as_str()), ("", "ok"));
}

#[test]
fn several_thinking_blocks_concatenate() {
    let t = "<|message_model|><|content_thinking|>a<|end_message|><|message_model|><|content_thinking|>b<|end_message|><|message_model|><|content_text|>c<|end_message|>";
    let m = check_all_splits(cfg(false, true), ParseStart::Auto, t);
    assert_eq!((m.reasoning_content.as_str(), m.content.as_str()), ("ab", "c"));
}

#[test]
fn continuation_starts_inside_the_block() {
    let m = check_all_splits(cfg(false, true), ParseStart::Reasoning, "more thought<|end_message|><|message_model|><|content_text|>done<|end_message|>");
    assert_eq!((m.reasoning_content.as_str(), m.content.as_str()), ("more thought", "done"));
    let m = check_all_splits(cfg(false, true), ParseStart::Content, " and more<|end_message|>");
    assert_eq!(m.content, " and more");
}

#[test]
fn literal_angle_text_is_not_a_marker() {
    let t = "<|message_model|><|content_text|>a <| b <|not_a_marker|> <<|end_message|>";
    let m = check_all_splits(cfg(false, true), ParseStart::Auto, t);
    assert_eq!(m.content, "a <| b <|not_a_marker|> <");
}

#[test]
fn truncated_tool_call_is_closed() {
    let t = "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"a\":\"xy";
    let m = check_all_splits(cfg(true, true), ParseStart::Auto, t);
    assert_eq!(m.tool_calls, vec![tc(1, "f", "{\"a\":\"xy\"}")]);
}

#[test]
fn args_stream_incrementally() {
    let mut p = parser(cfg(true, true), ParseStart::Auto);
    let mut seen = Vec::new();
    for chunk in ["<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"a\":\"x", "yz\",\"b\":1", "}}<|end_message|>"] {
        seen.push(p.push(chunk));
    }
    assert!(matches!(seen[0].first(), Some(Delta::ToolCallBegin { name, .. }) if name == "f"));
    assert!(seen[1].iter().any(|d| matches!(d, Delta::ToolCallArgs { text, .. } if text.contains("yz"))));
}

#[test]
fn unicode_and_end_sampling_marker() {
    let t = "<|message_model|><|content_text|>héllo 日本語 \u{1f600}<|end_message|><|content_model_end_sampling|>";
    let m = check_all_splits(cfg(false, true), ParseStart::Auto, t);
    assert_eq!(m.content, "héllo 日本語 \u{1f600}");
}
