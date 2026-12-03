//! Streaming parser for Inkling 2 output (see [`crate::inkling`] for the
//! wire format). Every marker is a special token rendered as text; text is
//! released as soon as it can no longer be the start of a marker.
//!
//! Blocks: thinking -> `reasoning_content` (blocks are concatenated,
//! whitespace-only reasoning is dropped), text -> `content`, tool block ->
//! `tool_calls`. With reasoning extraction off the thinking block stays in
//! `content`, markers included (llama.cpp `reasoning_format none`).

use crate::format::{MessageParser, ParseStart};
use crate::inkling::{END, HEADER, TEXT, THINK, TOOL_JSON};
use crate::inkling_tool::{ToolEvent, ToolScan};
use crate::parser::{partial_suffix_len, Delta, IdGen, ParsedMessage, ParserConfig, ToolCall};

const END_SAMPLING: &str = "<|content_model_end_sampling|>";
const TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
const TOOL_ERROR: &str = "<|content_tool_error|>";

const MARKERS: [&str; 8] = [HEADER, THINK, TEXT, TOOL_JSON, TOOL_TEXT, TOOL_ERROR, END, END_SAMPLING];

#[derive(Debug)]
enum State {
    /// Between blocks, after a role marker: free text is the function name.
    Header,
    Think,
    Text,
    Tool(Box<ToolScan>),
}

/// Parser for the Inkling block format.
#[derive(Debug)]
pub struct InklingParser {
    cfg: ParserConfig,
    state: State,
    buf: String,
    /// Text seen in the header (function name metadata).
    header: String,
    /// Leading whitespace of a reasoning that has not produced text yet.
    held_ws: String,
    msg: ParsedMessage,
    id_gen: IdGen,
}

impl InklingParser {
    pub fn new(cfg: ParserConfig, start: ParseStart) -> Self {
        let state = match start {
            ParseStart::Auto => State::Header,
            ParseStart::Reasoning => State::Think,
            ParseStart::Content => State::Text,
        };
        Self {
            cfg,
            state,
            buf: String::new(),
            header: String::new(),
            held_ws: String::new(),
            msg: ParsedMessage::default(),
            id_gen: IdGen::new(),
        }
    }

    /// Deterministic tool-call ids (`<prefix><n>`), for tests.
    pub fn with_id_prefix(mut self, prefix: &str) -> Self {
        self.id_gen = IdGen::Fixed(prefix.to_string(), 0);
        self
    }

    fn reasoning_to_content(&self) -> bool {
        !self.cfg.extract_reasoning
    }

    fn content(&mut self, out: &mut Vec<Delta>, s: &str) {
        if s.is_empty() {
            return;
        }
        self.msg.content.push_str(s);
        if let Some(Delta::Content(a)) = out.last_mut() {
            a.push_str(s);
        } else {
            out.push(Delta::Content(s.to_string()));
        }
    }

    fn reasoning(&mut self, out: &mut Vec<Delta>, s: &str) {
        if self.reasoning_to_content() {
            return self.content(out, s);
        }
        let mut text = std::mem::take(&mut self.held_ws);
        text.push_str(s);
        if self.msg.reasoning_content.is_empty() && text.trim().is_empty() {
            self.held_ws = text; // dropped later if nothing else comes
            return;
        }
        self.msg.reasoning_content.push_str(&text);
        if let Some(Delta::Reasoning(a)) = out.last_mut() {
            a.push_str(&text);
        } else {
            out.push(Delta::Reasoning(text));
        }
    }

    fn tool_events(&mut self, events: Vec<ToolEvent>, out: &mut Vec<Delta>) {
        for e in events {
            match e {
                ToolEvent::Begin(name) => {
                    let index = self.msg.tool_calls.len();
                    let id = self.id_gen.next();
                    self.msg.tool_calls.push(ToolCall { id: id.clone(), name: name.clone(), arguments: String::new() });
                    out.push(Delta::ToolCallBegin { index, id, name });
                }
                ToolEvent::Args(text) => {
                    let index = self.msg.tool_calls.len().saturating_sub(1);
                    if let Some(tc) = self.msg.tool_calls.last_mut() {
                        tc.arguments.push_str(&text);
                    }
                    out.push(Delta::ToolCallArgs { index, text });
                }
            }
        }
    }

    /// A marker was consumed in `state`: close the current block and open the next.
    fn on_marker(&mut self, marker: &str, out: &mut Vec<Delta>) {
        if let State::Tool(mut scan) = std::mem::replace(&mut self.state, State::Header) {
            let ev = scan.finish();
            self.tool_events(ev, out);
        } else if matches!(marker, END | END_SAMPLING) {
            // text between a role marker and the end of the block: no kind marker, so it is content
            let h = std::mem::take(&mut self.header);
            self.content(out, &h);
        }
        self.state = match marker {
            THINK => {
                if self.reasoning_to_content() {
                    self.content(out, THINK);
                }
                State::Think
            }
            TEXT | TOOL_TEXT | TOOL_ERROR => State::Text,
            TOOL_JSON if self.cfg.parse_tool_calls => State::Tool(Box::new(ToolScan::new(&self.header))),
            TOOL_JSON => State::Text,
            _ => State::Header, // HEADER, END, END_SAMPLING
        };
        self.header.clear();
    }

    fn run(&mut self, finishing: bool, out: &mut Vec<Delta>) {
        loop {
            let found = MARKERS
                .iter()
                .filter_map(|m| self.buf.find(m).map(|p| (p, *m)))
                .min_by_key(|(p, m)| (*p, std::cmp::Reverse(m.len())));
            let (take, marker) = match found {
                Some((p, m)) => (p, Some(m)),
                None => {
                    let hold = if finishing { 0 } else { partial_suffix_len(&self.buf, &MARKERS) };
                    (self.buf.len() - hold, None)
                }
            };
            // header text is held back (it may be a function name), the rest streams
            let chunk: String = self.buf.drain(..take).collect();
            match &mut self.state {
                State::Header => self.header.push_str(&chunk),
                State::Think => self.reasoning(out, &chunk),
                State::Text => self.content(out, &chunk),
                State::Tool(scan) => {
                    let ev = scan.push(&chunk);
                    self.tool_events(ev, out);
                }
            }
            match marker {
                Some(m) => {
                    self.buf.drain(..m.len());
                    let closing_think = matches!(self.state, State::Think) && self.reasoning_to_content();
                    self.on_marker(m, out);
                    if closing_think && m == END {
                        self.content(out, END);
                    }
                }
                None => break,
            }
        }
        if finishing {
            self.finish_state(out);
        }
    }

    fn finish_state(&mut self, out: &mut Vec<Delta>) {
        match std::mem::replace(&mut self.state, State::Header) {
            State::Tool(mut scan) => {
                let ev = scan.finish();
                self.tool_events(ev, out);
            }
            State::Header => {
                let h = std::mem::take(&mut self.header);
                self.content(out, &h);
            }
            _ => {}
        }
        self.held_ws.clear();
    }
}

impl MessageParser for InklingParser {
    fn push(&mut self, text: &str) -> Vec<Delta> {
        self.buf.push_str(text);
        let mut out = Vec::new();
        self.run(false, &mut out);
        out
    }
    fn finish(&mut self) -> Vec<Delta> {
        let mut out = Vec::new();
        self.run(true, &mut out);
        out
    }
    fn message(&self) -> &ParsedMessage {
        &self.msg
    }
    fn into_message(self: Box<Self>) -> ParsedMessage {
        self.msg
    }
}
