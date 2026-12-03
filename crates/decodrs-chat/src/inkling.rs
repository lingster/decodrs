//! Inkling 2: the model's turn is a list of blocks, each closed by
//! `<|end_message|>`:
//!
//! ```text
//! <|message_model|><|content_thinking|>reasoning<|end_message|>
//! <|message_model|><|content_text|>visible text<|end_message|>
//! <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
//! ```
//!
//! and generation ends with `<|content_model_end_sampling|>` (an EOG token).
//! The chat template ends between messages, so the model opens its own
//! `<|message_model|>`. Mirrors llama.cpp `common/parsers/inkling.cpp`.

use crate::format::{ChatFormat, ContinueKind, MessageParser, ParseStart};
use crate::inkling_parser::InklingParser;
use crate::parser::ParserConfig;

pub const HEADER: &str = "<|message_model|>";
pub const THINK: &str = "<|content_thinking|>";
pub const TEXT: &str = "<|content_text|>";
pub const TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const END: &str = "<|end_message|>";

#[derive(Debug)]
pub struct InklingFormat;

impl ChatFormat for InklingFormat {
    fn name(&self) -> &'static str {
        "inkling"
    }
    /// Same test as llama.cpp `is_inkling_template`.
    fn matches(&self, template: &str) -> bool {
        template.contains("<|message_user|>") && template.contains("<|content_image|>")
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
    fn supports_thinking(&self, _template: &str) -> bool {
        true
    }
    fn continuation(
        &self,
        _thinking: bool,
        reasoning: &str,
        content: &str,
        kind: ContinueKind,
    ) -> (String, ParseStart) {
        let mut gp = String::new();
        if !reasoning.is_empty() {
            gp = format!("{HEADER}{THINK}{reasoning}");
        }
        let mut start = if gp.is_empty() { ParseStart::Auto } else { ParseStart::Reasoning };
        if kind == ContinueKind::Content {
            if !gp.is_empty() {
                gp.push_str(END);
            }
            gp.push_str(&format!("{HEADER}{TEXT}{content}"));
            start = ParseStart::Content;
        }
        (gp, start)
    }
    fn start_after(&self, _generation_prompt: &str) -> ParseStart {
        ParseStart::Auto
    }
    fn new_parser(&self, cfg: ParserConfig, start: ParseStart) -> Box<dyn MessageParser> {
        Box::new(InklingParser::new(cfg, start))
    }
}
