//! Chat layer for bonsai-rs: OpenAI chat requests -> prompt (via the model's
//! own Jinja chat template, llama.cpp-compatible), and model output ->
//! `reasoning_content` / `content` / `tool_calls`, one-shot or streaming.
//!
//! Two wire formats, picked from the chat template ([`ChatFormat::detect`],
//! carried in [`ParserConfig::format`]): Gemma 4 (`<|channel>thought ...
//! <channel|>` reasoning, `<|tool_call>call:NAME{k:<|"|>v<|"|>}<tool_call|>`
//! calls, see `gemma.rs`) and, the default, Ternary-Bonsai-2 (Qwen3.5 family), see [`parser`]:
//! reasoning in `<think>...</think>` (the generation prompt opens the block),
//! tool calls as `<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>`.

mod gemma;
pub mod parser;
pub mod request;
pub mod stream;
pub mod template;

pub use parser::{
    random_id, ChatFormat, Delta, OutputParser, ParsedMessage, ParserConfig, ToolCall, ToolSpec,
};
pub use request::{ChatDefaults, ChatError, ChatFormatter, PreparedChat, ToolChoice, GEN_PREFIX};
pub use stream::{StopMatcher, Utf8Decoder};
pub use template::ChatTemplate;

/// The Ternary-Bonsai-2-27B chat template (identical to the GGUF
/// `tokenizer.chat_template`), used as a fallback and by tests / the mock engine.
pub const BONSAI_CHAT_TEMPLATE: &str = include_str!("../tests/fixtures/chat_template.jinja");
pub const BONSAI_BOS_TOKEN: &str = "<|endoftext|>";
pub const BONSAI_EOS_TOKEN: &str = "<|im_end|>";
