//! Mistral v15 / Ministral 3 / NemoChonk wire format:
//!
//! ```text
//! [THINK]reasoning[/THINK]visible text[TOOL_CALLS]NAME[ARGS]{"arg":...}
//! ```
//!
//! Mirrors llama.cpp `common/parsers/ministral3.cpp`:
//! * optional `[THINK]...[/THINK]` (or up to `[TOOL_CALLS]`) -> `reasoning_content`
//! * visible text up to `[TOOL_CALLS]` -> `content`
//! * repeated `[TOOL_CALLS]<name>[ARGS]<json-object>` -> `tool_calls`

use crate::format::{ChatFormat, ContinueKind, MessageParser, ParseStart};
use crate::parser::{partial_suffix_len, Delta, IdGen, ParsedMessage, ParserConfig, ToolCall};

pub const THINK_OPEN: &str = "[THINK]";
pub const THINK_CLOSE: &str = "[/THINK]";
pub const TOOL_CALLS: &str = "[TOOL_CALLS]";
pub const ARGS: &str = "[ARGS]";

#[derive(Debug)]
pub struct MistralFormat;

impl ChatFormat for MistralFormat {
    fn name(&self) -> &'static str {
        "mistral"
    }

    /// Mirrors llama.cpp `common_chat_dialect_ministral_3`.
    fn matches(&self, template: &str) -> bool {
        template.contains("[SYSTEM_PROMPT]")
            && template.contains(TOOL_CALLS)
            && template.contains(ARGS)
            && !template.contains("[CALL_ID]")
    }

    fn probes_reasoning_effort(&self) -> bool {
        true
    }

    fn typed_content(&self) -> bool {
        true
    }

    fn rejects_tool_call_continuation(&self) -> bool {
        true
    }

    fn supports_thinking(&self, template: &str) -> bool {
        template.contains(THINK_OPEN)
    }

    fn continuation(
        &self,
        thinking: bool,
        reasoning: &str,
        content: &str,
        kind: ContinueKind,
    ) -> (String, ParseStart) {
        let mut gp = String::new();
        if thinking {
            gp.push_str(THINK_OPEN);
            gp.push_str(reasoning);
            if kind == ContinueKind::Content {
                gp.push_str(THINK_CLOSE);
            }
        }
        if kind == ContinueKind::Content {
            gp.push_str(content);
        }
        let start = if kind == ContinueKind::Reasoning && thinking {
            ParseStart::Reasoning
        } else {
            ParseStart::Content
        };
        (gp, start)
    }

    fn start_after(&self, gp: &str) -> ParseStart {
        match gp.rfind(THINK_OPEN) {
            Some(i) if !gp[i..].contains(THINK_CLOSE) => ParseStart::Reasoning,
            _ => ParseStart::Auto,
        }
    }

    fn new_parser(&self, cfg: ParserConfig, start: ParseStart) -> Box<dyn MessageParser> {
        Box::new(MistralParser::new(cfg, start))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Start,
    Reasoning,
    Content,
    ToolName,
    ToolArgs,
}

#[derive(Debug)]
pub struct MistralParser {
    cfg: ParserConfig,
    state: State,
    buf: String,
    msg: ParsedMessage,
    id_gen: IdGen,
}

impl MistralParser {
    pub fn new(cfg: ParserConfig, start: ParseStart) -> Self {
        let state = if !cfg.extract_reasoning {
            State::Content
        } else {
            match start {
                ParseStart::Auto if !cfg.start_in_reasoning => State::Start,
                ParseStart::Auto | ParseStart::Reasoning => State::Reasoning,
                ParseStart::Content => State::Content,
            }
        };
        Self {
            cfg,
            state,
            buf: String::new(),
            msg: ParsedMessage::default(),
            id_gen: IdGen::new(),
        }
    }

    pub fn with_id_prefix(mut self, prefix: &str) -> Self {
        self.id_gen = IdGen::Fixed(prefix.to_string(), 0);
        self
    }

    fn emit_reasoning(&mut self, out: &mut Vec<Delta>, s: &str) {
        if s.is_empty() {
            return;
        }
        self.msg.reasoning_content.push_str(s);
        if let Some(Delta::Reasoning(prev)) = out.last_mut() {
            prev.push_str(s);
        } else {
            out.push(Delta::Reasoning(s.to_string()));
        }
    }

    fn emit_content(&mut self, out: &mut Vec<Delta>, s: &str) {
        if s.is_empty() {
            return;
        }
        self.msg.content.push_str(s);
        if let Some(Delta::Content(prev)) = out.last_mut() {
            prev.push_str(s);
        } else {
            out.push(Delta::Content(s.to_string()));
        }
    }

    fn emit_tool_args(&mut self, out: &mut Vec<Delta>, s: &str) {
        if s.is_empty() {
            return;
        }
        let idx = self.msg.tool_calls.len() - 1;
        self.msg.tool_calls[idx].arguments.push_str(s);
        if let Some(Delta::ToolCallArgs { index, text }) = out.last_mut() {
            if *index == idx {
                text.push_str(s);
                return;
            }
        }
        out.push(Delta::ToolCallArgs {
            index: idx,
            text: s.to_string(),
        });
    }

    fn step(&mut self, fin: bool, out: &mut Vec<Delta>) {
        loop {
            match self.state {
                State::Start => {
                    if self.buf.starts_with(THINK_OPEN) {
                        self.buf.drain(..THINK_OPEN.len());
                        self.state = State::Reasoning;
                        continue;
                    }
                    if !fin && THINK_OPEN.starts_with(self.buf.as_str()) {
                        return;
                    }
                    self.state = State::Content;
                }
                State::Reasoning => {
                    let close_pos = self.buf.find(THINK_CLOSE);
                    let tool_pos = if self.cfg.parse_tool_calls {
                        self.buf.find(TOOL_CALLS)
                    } else {
                        None
                    };
                    match (close_pos, tool_pos) {
                        (Some(c), Some(t)) if t < c => {
                            let head: String = self.buf.drain(..t).collect();
                            self.emit_reasoning(out, &head);
                            self.state = State::Content;
                        }
                        (Some(c), _) => {
                            let head: String = self.buf.drain(..c).collect();
                            self.emit_reasoning(out, &head);
                            self.buf.drain(..THINK_CLOSE.len());
                            self.state = State::Content;
                        }
                        (None, Some(t)) => {
                            let head: String = self.buf.drain(..t).collect();
                            self.emit_reasoning(out, &head);
                            self.state = State::Content;
                        }
                        (None, None) => {
                            let keep = if fin {
                                0
                            } else if self.cfg.parse_tool_calls {
                                partial_suffix_len(&self.buf, &[THINK_CLOSE, TOOL_CALLS])
                            } else {
                                partial_suffix_len(&self.buf, &[THINK_CLOSE])
                            };
                            let emit_len = self.buf.len() - keep;
                            if emit_len > 0 {
                                let head: String = self.buf.drain(..emit_len).collect();
                                self.emit_reasoning(out, &head);
                            }
                            return;
                        }
                    }
                }
                State::Content => {
                    if !self.cfg.parse_tool_calls {
                        let rest = std::mem::take(&mut self.buf);
                        self.emit_content(out, &rest);
                        return;
                    }
                    if let Some(pos) = self.buf.find(TOOL_CALLS) {
                        let head: String = self.buf.drain(..pos).collect();
                        self.emit_content(out, &head);
                        self.buf.drain(..TOOL_CALLS.len());
                        self.state = State::ToolName;
                        continue;
                    }
                    let keep = if fin {
                        0
                    } else {
                        partial_suffix_len(&self.buf, &[TOOL_CALLS])
                    };
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 {
                        let head: String = self.buf.drain(..emit_len).collect();
                        self.emit_content(out, &head);
                    }
                    return;
                }
                State::ToolName => {
                    if let Some(pos) = self.buf.find(ARGS) {
                        let name = self.buf[..pos].trim().to_string();
                        self.buf.drain(..pos + ARGS.len());
                        let index = self.msg.tool_calls.len();
                        let id = self.id_gen.next();
                        self.msg.tool_calls.push(ToolCall {
                            id: id.clone(),
                            name: name.clone(),
                            arguments: String::new(),
                        });
                        out.push(Delta::ToolCallBegin { index, id, name });
                        self.state = State::ToolArgs;
                        continue;
                    }
                    if fin {
                        let rest = std::mem::take(&mut self.buf);
                        if !rest.is_empty() {
                            self.emit_content(out, TOOL_CALLS);
                            self.emit_content(out, &rest);
                        }
                    }
                    return;
                }
                State::ToolArgs => {
                    if let Some(pos) = self.buf.find(TOOL_CALLS) {
                        let head: String = self.buf.drain(..pos).collect();
                        self.emit_tool_args(out, &head);
                        self.buf.drain(..TOOL_CALLS.len());
                        self.state = State::ToolName;
                        continue;
                    }
                    let keep = if fin {
                        0
                    } else {
                        partial_suffix_len(&self.buf, &[TOOL_CALLS])
                    };
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 {
                        let head: String = self.buf.drain(..emit_len).collect();
                        self.emit_tool_args(out, &head);
                    }
                    return;
                }
            }
        }
    }
}

impl MessageParser for MistralParser {
    fn push(&mut self, text: &str) -> Vec<Delta> {
        self.buf.push_str(text);
        let mut out = Vec::new();
        self.step(false, &mut out);
        out
    }

    fn finish(&mut self) -> Vec<Delta> {
        let mut out = Vec::new();
        self.step(true, &mut out);
        out
    }

    fn message(&self) -> &ParsedMessage {
        &self.msg
    }

    fn into_message(self: Box<Self>) -> ParsedMessage {
        self.msg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_think_and_content_streaming() {
        let cfg = ParserConfig {
            extract_reasoning: true,
            parse_tool_calls: true,
            ..Default::default()
        };
        let mut p = MistralParser::new(cfg, ParseStart::Auto).with_id_prefix("call_");
        let full = "[THINK]Let me think.[/THINK]Answer is 42.[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}";
        for ch in full.chars() {
            let mut s = [0u8; 4];
            p.push(ch.encode_utf8(&mut s));
        }
        p.finish();
        assert_eq!(p.message().reasoning_content, "Let me think.");
        assert_eq!(p.message().content, "Answer is 42.");
        assert_eq!(p.message().tool_calls.len(), 1);
        assert_eq!(p.message().tool_calls[0].name, "get_weather");
        assert_eq!(p.message().tool_calls[0].arguments, "{\"city\":\"Paris\"}");
    }

    #[test]
    fn unterminated_think_stays_reasoning() {
        let cfg = ParserConfig {
            extract_reasoning: true,
            ..Default::default()
        };
        let mut p = MistralParser::new(cfg, ParseStart::Auto);
        p.push("[THINK]still thinking...");
        p.finish();
        assert_eq!(p.message().reasoning_content, "still thinking...");
        assert_eq!(p.message().content, "");
    }

    #[test]
    fn no_think_extraction_keeps_inline() {
        let cfg = ParserConfig {
            extract_reasoning: false,
            ..Default::default()
        };
        let mut p = MistralParser::new(cfg, ParseStart::Auto);
        p.push("[THINK]hi[/THINK]world");
        p.finish();
        assert_eq!(p.message().reasoning_content, "");
        assert_eq!(p.message().content, "[THINK]hi[/THINK]world");
    }
}
