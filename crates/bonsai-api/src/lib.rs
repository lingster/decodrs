//! Shared contract between the inference engine and the HTTP/chat layer.
//! Kept dependency-free so every crate can depend on it.

/// Sampling and stopping parameters for one generation.
#[derive(Clone, Debug)]
pub struct GenParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    /// Drop tokens whose probability is below `min_p` x the top probability (0 disables).
    pub min_p: f32,
    pub seed: Option<u64>,
    /// Reuse the longest common token prefix with the previous request.
    pub cache_prompt: bool,
}

impl Default for GenParams {
    fn default() -> Self {
        Self { max_tokens: 4096, temperature: 1.0, top_p: 0.95, top_k: 20, min_p: 0.05, seed: None, cache_prompt: true }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// Model emitted an end-of-generation token.
    Eos,
    /// `max_tokens` or the context window was reached.
    Length,
    /// The `on_token` callback returned `false` (stop string hit, client gone).
    Cancelled,
}

#[derive(Clone, Debug, Default)]
pub struct GenStats {
    pub prompt_tokens: usize,
    /// Prompt tokens actually evaluated (prompt_tokens minus the cached prefix).
    pub prompt_eval_tokens: usize,
    pub prompt_ms: f64,
    pub completion_tokens: usize,
    pub completion_ms: f64,
}

/// A loaded model that can tokenize and generate. Implementations serialise
/// access internally; callers may invoke from any thread.
pub trait Engine: Send + Sync {
    /// Text -> token ids. `parse_special` makes control tokens such as
    /// `<|im_start|>` map to their single ids.
    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32>;
    /// Raw bytes of one token (may be a partial UTF-8 sequence).
    fn token_bytes(&self, token: u32) -> Vec<u8>;
    /// True for end-of-generation tokens (never passed to `on_token`).
    fn is_eog(&self, token: u32) -> bool;
    /// Context window in tokens.
    fn n_ctx(&self) -> usize;
    /// The GGUF `tokenizer.chat_template` Jinja source, if present.
    fn chat_template(&self) -> Option<String>;
    /// BOS / EOS token text for the template (`bos_token`, `eos_token`).
    fn bos_token(&self) -> String;
    fn eos_token(&self) -> String;
    /// Evaluate `prompt` then sample until a stop condition. `on_token` is
    /// called once per generated non-EOG token; returning `false` cancels.
    fn generate(
        &self,
        prompt: &[u32],
        params: &GenParams,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(GenStats, StopReason), String>;
}

/// Identifier of a saved model state (see [`Forward::snapshot`]).
pub type SnapshotId = u64;

/// One sequence of a loaded model: the stateful forward pass an [`Engine`] is
/// built on. The model has recurrent layers, so its state cannot be truncated
/// to an arbitrary position; rewinding is only possible to a snapshot.
pub trait Forward: Send {
    fn n_ctx(&self) -> usize;
    fn n_vocab(&self) -> usize;
    /// Number of tokens evaluated so far in the current state.
    fn n_past(&self) -> usize;
    /// Evaluate `tokens` at positions `n_past()..` and return the logits
    /// (`n_vocab`) for the last one. `tokens` must be non-empty and fit in `n_ctx`.
    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String>;
    /// Forget everything (n_past = 0). Does not drop snapshots.
    fn reset(&mut self);
    /// Save the state at the current `n_past()` so it can be restored later.
    /// May fail when out of memory; callers should then drop older snapshots.
    fn snapshot(&mut self) -> Result<SnapshotId, String>;
    /// Return to a snapshot's state and position. The snapshot stays valid.
    /// Only valid if the tokens up to that position are the ones it was taken with.
    fn restore(&mut self, id: SnapshotId) -> Result<(), String>;
    fn drop_snapshot(&mut self, id: SnapshotId);
}
