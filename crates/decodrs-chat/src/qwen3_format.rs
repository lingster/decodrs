//! Qwen3 (Qwen3-0.6B and family): ChatML like Qwen3.5, but the generation
//! prompt does not open `<think>` (the model writes it), and tool calls are
//! Hermes-style JSON inside `<tool_call>` with `arguments` kept as written,
//! as llama.cpp returns them.

use crate::format::{ChatFormat, ContinueKind, MessageParser, ParseStart, QwenFormat};
use crate::parser::{OutputParser, ParserConfig};

/// Qwen3's tool-call instruction in its chat template.
const MARK: &str = r#"<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"#;

#[derive(Debug)]
pub struct Qwen3Format;

impl ChatFormat for Qwen3Format {
    fn name(&self) -> &'static str {
        "qwen3"
    }
    fn matches(&self, template: &str) -> bool {
        template.contains(MARK)
    }
    fn probes_reasoning_effort(&self) -> bool {
        QwenFormat.probes_reasoning_effort()
    }
    fn typed_content(&self) -> bool {
        QwenFormat.typed_content()
    }
    fn rejects_tool_call_continuation(&self) -> bool {
        QwenFormat.rejects_tool_call_continuation()
    }
    fn supports_thinking(&self, template: &str) -> bool {
        QwenFormat.supports_thinking(template)
    }
    fn continuation(&self, thinking: bool, reasoning: &str, content: &str, kind: ContinueKind) -> (String, ParseStart) {
        QwenFormat.continuation(thinking, reasoning, content, kind)
    }
    fn start_after(&self, generation_prompt: &str) -> ParseStart {
        QwenFormat.start_after(generation_prompt)
    }
    fn new_parser(&self, cfg: ParserConfig, _start: ParseStart) -> Box<dyn MessageParser> {
        Box::new(OutputParser::new(cfg).qwen3())
    }
}
