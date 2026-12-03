//! Qwen3.8-Flash-Next (`qwen4exp`): the same wire format as the first model
//! (ChatML turns, `<think>` reasoning, `<tool_call><function=..><parameter=..>`
//! calls, parsed like llama.cpp `common/parsers/qwen3-coder.cpp`), so parsing
//! and continuation are delegated to [`QwenFormat`]. The one parsing change is
//! the newer llama.cpp rule that the newline before `</think>` is not part of the
//! reasoning. The other differences are in the
//! request handling of the newer llama.cpp server this model is compared
//! against: the template renders string and typed content alike, so content
//! arrays reach it as typed parts; the effort levels are probed (the template
//! raises on unknown levels); a prefilled assistant message with tool calls is
//! refused.

use crate::format::{ChatFormat, ContinueKind, MessageParser, ParseStart, QwenFormat};
use crate::parser::{OutputParser, ParserConfig};

#[derive(Debug)]
pub struct Qwen4Format;

const BASE: QwenFormat = QwenFormat;

impl ChatFormat for Qwen4Format {
    fn name(&self) -> &'static str {
        "qwen4"
    }
    /// The Qwen tool-call template whose system messages are merged and which
    /// accepts the `developer` role (`merged_system`), as in this model's GGUF.
    fn matches(&self, template: &str) -> bool {
        template.contains("<function=") && template.contains("<parameter=") && template.contains("merged_system")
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
        BASE.supports_thinking(template)
    }
    fn continuation(&self, thinking: bool, reasoning: &str, content: &str, kind: ContinueKind) -> (String, ParseStart) {
        BASE.continuation(thinking, reasoning, content, kind)
    }
    fn start_after(&self, generation_prompt: &str) -> ParseStart {
        BASE.start_after(generation_prompt)
    }
    fn new_parser(&self, cfg: ParserConfig, _start: ParseStart) -> Box<dyn MessageParser> {
        Box::new(OutputParser::new(cfg).with_think_newline_trimmed())
    }
}
