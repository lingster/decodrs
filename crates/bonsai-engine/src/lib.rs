//! `ModelEngine`: a [`bonsai_api::Engine`] over any [`bonsai_api::Forward`]
//! (Ternary-Bonsai-2 / qwen35: [`CpuForward`] or the GPU pass; Gemma 4:
//! `bonsai_model::gemma4::Gemma4Forward`), with
//!
//! * the GGUF tokenizer glue ([`vocab`]),
//! * a llama.cpp-compatible sampler ([`sampler`]),
//! * a prompt cache built on recurrent-state snapshots ([`session`]).
//!
//! Locking: `tokenize`, `token_bytes`, `is_eog`, `n_ctx` and the template
//! getters never touch the generation mutex, so the server may call them from
//! inside `on_token` and from other requests while a generation runs.
//! Concurrent `generate` calls queue on the mutex (one sequence).

pub mod cpu;
pub mod sampler;
pub mod session;
pub mod suppress;
pub mod vocab;

use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use bonsai_api::{Engine, Forward, GenParams, GenStats, StopReason};
use bonsai_tok::{Tokenizer, TokenizerKind};

pub use cpu::{load_cpu_forward, CpuForward};
pub use session::{CacheConfig, Resume, Session, SnapInfo, SnapKind};
pub use suppress::Suppress;
pub use vocab::{suppress_tokens, tokenizer_from_gguf, vocab_from_gguf, ChatMeta};

pub struct ModelEngine {
    tok: Tokenizer,
    meta: ChatMeta,
    n_ctx: usize,
    session: Mutex<Session>,
}

impl ModelEngine {
    /// Build an engine from a forward pass, its tokenizer and template strings.
    /// Message boundaries for snapshot placement: see [`message_boundaries`].
    pub fn new(
        forward: Box<dyn Forward>,
        tokenizer: Tokenizer,
        meta: ChatMeta,
        cache: CacheConfig,
    ) -> Self {
        let n_ctx = forward.n_ctx();
        let session = Session::new(forward, cache, message_boundaries(&tokenizer));
        Self {
            tok: tokenizer,
            meta,
            n_ctx,
            session: Mutex::new(session),
        }
    }

    /// Like [`ModelEngine::new`], reading the tokenizer and template from the
    /// GGUF at `path`. The vocab's `tokenizer.ggml.suppress_tokens` (if any)
    /// are never sampled ([`Suppress`]).
    pub fn from_gguf(
        path: impl AsRef<Path>,
        forward: Box<dyn Forward>,
        cache: CacheConfig,
    ) -> Result<Self, String> {
        let path = path.as_ref();
        let g =
            bonsai_gguf::GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let (tok, meta) = tokenizer_from_gguf(&g)?;
        if tok.n_vocab() > forward.n_vocab() {
            return Err(format!(
                "tokenizer has {} tokens but the model outputs {} logits",
                tok.n_vocab(),
                forward.n_vocab()
            ));
        }
        let forward = Suppress::wrap(forward, suppress_tokens(&g)?);
        Ok(Self::new(forward, tok, meta, cache))
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }

    /// Lock the session (waits for a running generation). For diagnostics/tests.
    pub fn session(&self) -> MutexGuard<'_, Session> {
        self.session.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Token ids that end a message, for the prompt cache's snapshot placement
/// (a snapshot is planned just after them, see [`session`]).
///
/// * Qwen3.5 (ChatML): the EOG ids (`<|im_end|>`, ...), as before.
/// * Gemma 4: `<turn|>` (end of every turn: `<|turn>role\n ... <turn|>\n`)
///   and `<tool_response|>` (end of a tool result, which stays inside the
///   model turn: `<tool_call|><|tool_response>response:...<tool_response|>`).
///   The other EOG ids (`<eos>`, `<|tool_response>`) are left out: `<eos>`
///   never occurs in a prompt, and a snapshot after `<|tool_response>`
///   is superseded by the one after `<tool_response|>` a few tokens later.
pub fn message_boundaries(tok: &Tokenizer) -> Vec<u32> {
    match tok.kind() {
        TokenizerKind::Qwen35 => tok.eog_ids().to_vec(),
        TokenizerKind::Gemma4 => {
            let v: Vec<u32> = ["<turn|>", "<tool_response|>"]
                .iter()
                .filter_map(|t| tok.token_id(t))
                .collect();
            if v.is_empty() {
                tok.eog_ids().to_vec()
            } else {
                v
            }
        }
    }
}

impl Engine for ModelEngine {
    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.tok.encode(text, parse_special)
    }

    fn token_bytes(&self, token: u32) -> Vec<u8> {
        self.tok.token_bytes(token).to_vec()
    }

    fn token_piece(&self, token: u32, special: bool) -> Vec<u8> {
        self.tok.token_piece(token, special).to_vec()
    }

    fn add_bos_id(&self) -> Option<u32> {
        if self.tok.add_bos() {
            self.tok.bos_id()
        } else {
            None
        }
    }

    fn is_eog(&self, token: u32) -> bool {
        self.tok.is_eog(token)
    }

    fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    fn chat_template(&self) -> Option<String> {
        self.meta.chat_template.clone()
    }

    fn bos_token(&self) -> String {
        self.meta.bos_token.clone()
    }

    fn eos_token(&self) -> String {
        self.meta.eos_token.clone()
    }

    fn generate(
        &self,
        prompt: &[u32],
        params: &GenParams,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(GenStats, StopReason), String> {
        let tok = &self.tok;
        self.session()
            .generate(prompt, params, &|t| tok.is_eog(t), on_token)
    }
}
