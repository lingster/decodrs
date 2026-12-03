//! `MockEngine`: a scripted [`Engine`] with char-level fake tokens, used by
//! tests and by `decodrs-server --mock`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use decodrs_api::{Engine, GenParams, GenStats, StopReason};
use serde_json::Value;

/// Token id that `is_eog` reports (never produced by `generate`).
pub const MOCK_EOG: u32 = 0x1F_FFFF;
/// Ids >= this encode a single raw byte (`id - MOCK_BYTE_BASE`).
pub const MOCK_BYTE_BASE: u32 = 0x20_0000;

type ScriptFn = dyn Fn(&str) -> String + Send + Sync;

/// What the mock engine "generates" for a prompt.
#[derive(Clone)]
pub enum Script {
    /// Always the same output.
    Fixed(String),
    /// Computed from the prompt text.
    Func(Arc<ScriptFn>),
}

impl Script {
    pub fn func(f: impl Fn(&str) -> String + Send + Sync + 'static) -> Self {
        Script::Func(Arc::new(f))
    }
}

/// Observations made by the mock, for test assertions.
#[derive(Default, Debug)]
pub struct MockRecord {
    pub prompts: Mutex<Vec<String>>,
    pub params: Mutex<Vec<GenParams>>,
    pub stop_reasons: Mutex<Vec<StopReason>>,
    pub generated_tokens: AtomicUsize,
}

pub struct MockEngine {
    script: Mutex<Script>,
    pub n_ctx: usize,
    /// Sleep between generated tokens.
    pub token_delay: Duration,
    /// Emit each output char as one token per UTF-8 byte (exercises UTF-8 assembly).
    pub byte_tokens: bool,
    template: String,
    pub record: MockRecord,
    last_prompt: Mutex<Vec<u32>>,
}

impl MockEngine {
    pub fn new(script: Script) -> Self {
        Self {
            script: Mutex::new(script),
            n_ctx: 4096,
            token_delay: Duration::ZERO,
            byte_tokens: false,
            template: decodrs_chat::DECODRS_CHAT_TEMPLATE.to_string(),
            record: MockRecord::default(),
            last_prompt: Mutex::new(Vec::new()),
        }
    }

    /// Mock with the default chat behaviour used by `--mock`.
    pub fn chat_default() -> Self {
        Self::new(Script::func(default_chat_script))
    }

    pub fn set_script(&self, script: Script) {
        *self.script.lock().unwrap() = script;
    }

    fn detok(tokens: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &t in tokens {
            bytes.extend(token_to_bytes(t));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn token_to_bytes(t: u32) -> Vec<u8> {
    if t >= MOCK_BYTE_BASE {
        return vec![(t - MOCK_BYTE_BASE) as u8];
    }
    match char::from_u32(t) {
        Some(c) if t != MOCK_EOG => c.to_string().into_bytes(),
        _ => Vec::new(),
    }
}

impl Engine for MockEngine {
    fn tokenize(&self, text: &str, _parse_special: bool) -> Vec<u32> {
        text.chars().map(|c| c as u32).collect()
    }

    fn token_bytes(&self, token: u32) -> Vec<u8> {
        token_to_bytes(token)
    }

    fn is_eog(&self, token: u32) -> bool {
        token == MOCK_EOG
    }

    fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    fn chat_template(&self) -> Option<String> {
        Some(self.template.clone())
    }

    fn bos_token(&self) -> String {
        decodrs_chat::DECODRS_BOS_TOKEN.into()
    }

    fn eos_token(&self) -> String {
        decodrs_chat::DECODRS_EOS_TOKEN.into()
    }

    fn generate(
        &self,
        prompt: &[u32],
        params: &GenParams,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(GenStats, StopReason), String> {
        let t0 = Instant::now();
        let prompt_text = Self::detok(prompt);
        self.record
            .prompts
            .lock()
            .unwrap()
            .push(prompt_text.clone());
        self.record.params.lock().unwrap().push(params.clone());
        let cached = {
            let mut last = self.last_prompt.lock().unwrap();
            let common = if params.cache_prompt {
                last.iter().zip(prompt).take_while(|(a, b)| a == b).count()
            } else {
                0
            };
            *last = prompt.to_vec();
            common.min(prompt.len().saturating_sub(1))
        };
        let output = match &*self.script.lock().unwrap() {
            Script::Fixed(s) => s.clone(),
            Script::Func(f) => f(&prompt_text),
        };
        let mut tokens: Vec<u32> = Vec::new();
        for c in output.chars() {
            if self.byte_tokens {
                let mut b = [0u8; 4];
                tokens.extend(
                    c.encode_utf8(&mut b)
                        .bytes()
                        .map(|x| MOCK_BYTE_BASE + x as u32),
                );
            } else {
                tokens.push(c as u32);
            }
        }
        let prompt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let mut stats = GenStats {
            prompt_tokens: prompt.len(),
            prompt_eval_tokens: prompt.len() - cached,
            prompt_ms,
            completion_tokens: 0,
            completion_ms: 0.0,
            ..GenStats::default()
        };
        let budget = params
            .max_tokens
            .min(self.n_ctx.saturating_sub(prompt.len()));
        let mut reason = StopReason::Eos;
        for &t in &tokens {
            if stats.completion_tokens >= budget {
                reason = StopReason::Length;
                break;
            }
            if !self.token_delay.is_zero() {
                std::thread::sleep(self.token_delay);
            }
            stats.completion_tokens += 1;
            self.record.generated_tokens.fetch_add(1, Ordering::SeqCst);
            if !on_token(t) {
                reason = StopReason::Cancelled;
                break;
            }
        }
        stats.completion_ms = t1.elapsed().as_secs_f64() * 1000.0;
        self.record.stop_reasons.lock().unwrap().push(reason);
        Ok((stats, reason))
    }
}

/// Default `--mock` behaviour: think briefly, then call the first declared
/// tool (filling required parameters with placeholders) unless the last turn
/// is a tool result, in which case answer in plain text.
pub fn default_chat_script(prompt: &str) -> String {
    let thinking_open = prompt.ends_with("<think>\n");
    let last_user = prompt
        .rsplit("<|im_start|>user\n")
        .next()
        .and_then(|s| s.split("<|im_end|>").next())
        .unwrap_or("")
        .trim()
        .to_string();
    let after_tool = last_user.starts_with("<tool_response>");
    let think = |s: &str| {
        if thinking_open {
            format!("{s}\n</think>\n\n")
        } else {
            String::new()
        }
    };

    if !after_tool {
        if let Some(tool) = first_tool(prompt) {
            let name = tool["function"]["name"]
                .as_str()
                .unwrap_or("tool")
                .to_string();
            let params = &tool["function"]["parameters"];
            let required: Vec<String> = params["required"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            let mut body = String::new();
            for p in &required {
                let ty = params["properties"][p]["type"].as_str().unwrap_or("string");
                let v = match ty {
                    "number" | "integer" => "1".to_string(),
                    "boolean" => "true".to_string(),
                    "array" => "[]".to_string(),
                    "object" => "{}".to_string(),
                    _ if p == "command" => "echo hello from bonsai mock".to_string(),
                    _ => "mock".to_string(),
                };
                body.push_str(&format!("<parameter={p}>\n{v}\n</parameter>\n"));
            }
            return format!(
                "{}<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>",
                think(&format!("The user needs the {name} tool. I will call it."))
            );
        }
    }
    let shown: String = last_user.chars().take(200).collect();
    if after_tool {
        format!(
            "{}Mock answer: the tool returned {} characters.",
            think("The tool returned a result."),
            shown.len()
        )
    } else {
        format!(
            "{}Hello from the decodrs mock engine. You said: {shown}",
            think("The user wrote something. I will reply.")
        )
    }
}

fn first_tool(prompt: &str) -> Option<Value> {
    let start = prompt.find("<tools>\n")? + "<tools>\n".len();
    let line = prompt[start..].lines().next()?;
    serde_json::from_str(line).ok()
}
