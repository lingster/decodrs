//! Hyper-parameters of an `inkling2_loop` GGUF, read the way upstream
//! llama.cpp's `llama_model_inkling2::load_arch_hparams` and
//! `llama_model_inkling2_loop::load_arch_hparams` read them, plus the same
//! validation. See `docs/inkling2-architecture.md`.

use decodrs_gguf::GgufFile;

use crate::hparams::ModelError;

/// The architecture string this module implements.
pub const ARCH: &str = "inkling2_loop";

/// Model hyper-parameters. Per-layer arrays in the file must be uniform
/// (they are for Inkling-2-Mini); anything else is rejected.
#[derive(Clone, Debug)]
pub struct InklingHparams {
    /// Rows of `token_embd` / `output` (201024, padded).
    pub n_vocab_padded: usize,
    /// Real vocabulary (200058); logits past it are dropped.
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    /// Residual width (2304).
    pub n_embd: usize,
    /// Physical layers in the file (24).
    pub n_layer: usize,
    /// Query heads (24) and key/value heads (8); query head `h` reads kv head `h / 3`.
    pub n_head: usize,
    pub n_head_kv: usize,
    /// Head width of q, k and v (128).
    pub head_dim: usize,
    /// eps of every weighted RMS norm and of the V norm (1e-6).
    pub f_norm_rms_eps: f32,
    /// L2 threshold of the q and k clips (22.627417 = 16 sqrt 2).
    pub f_qk_clip: f32,
    /// Width of the relative-position query per head (16).
    pub n_relative: usize,
    /// Distances with a learned bias on full-attention layers (1024).
    pub n_relative_extent: usize,
    /// L2 threshold of the relative-position query clip (8).
    pub f_relative_clip: f32,
    /// Positions past which full-attention q and r are log-scaled (8192).
    pub n_log_scale_floor: usize,
    pub f_log_scale_alpha: f32,
    /// Sliding window in keys, current token included (1024).
    pub n_swa: usize,
    /// `swa[il]`: physical layer `il` is a sliding-window layer.
    pub swa: Vec<bool>,
    /// Short-convolution taps (4); the state keeps the last `n_conv - 1` inputs.
    pub n_conv: usize,
    /// Layers per attention-residual block (6).
    pub attn_res_block: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    /// Expert hidden width (1152); `gate_up` has twice as many rows.
    pub n_ff_exp: usize,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    /// Routing weights are multiplied by this after normalisation (8).
    pub expert_weights_scale: f32,
    /// `cap * tanh(logit / cap)`; 0 disables (30).
    pub f_final_logit_softcapping: f32,
    /// Looped core `[loop_start, loop_end)` run `n_passes` times (6, 18, 3).
    pub loop_start: usize,
    pub loop_end: usize,
    pub n_passes: usize,
    /// Rank of the loop controllers (64).
    pub gate_rank: usize,
    pub eos_token_id: Option<u32>,
}

impl InklingHparams {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        let arch = g
            .meta_str("general.architecture")
            .ok_or_else(|| ModelError::MissingKey("general.architecture".into()))?;
        if arch != ARCH {
            return Err(ModelError::Unsupported(format!("architecture '{arch}' is not {ARCH}")));
        }
        let key = |s: &str| format!("{ARCH}.{s}");
        let req_u = |s: &str| g.meta_u64(&key(s)).map(|v| v as usize).ok_or(ModelError::MissingKey(key(s)));
        let req_f = |s: &str| g.meta_f32(&key(s)).ok_or(ModelError::MissingKey(key(s)));
        // a scalar, or an array whose entries must all be equal
        let uniform = |s: &str| -> Result<usize, ModelError> {
            if let Some(v) = g.meta_u64(&key(s)) {
                return Ok(v as usize);
            }
            let v = g.meta_i64_array(&key(s)).ok_or(ModelError::MissingKey(key(s)))?;
            match v.first() {
                Some(&f) if v.iter().all(|&x| x == f) => Ok(f as usize),
                _ => Err(ModelError::Unsupported(format!("{}: per-layer values differ", key(s)))),
            }
        };
        let n_layer = req_u("block_count")?;
        let swa: Vec<bool> = g
            .meta_i64_array(&key("attention.sliding_window_pattern"))
            .ok_or(ModelError::MissingKey(key("attention.sliding_window_pattern")))?
            .iter()
            .map(|&b| b != 0)
            .collect();
        let head_dim = req_u("attention.key_length")?;
        let hp = InklingHparams {
            n_vocab_padded: req_u("vocab_size")?,
            n_vocab: req_u("vocab_size_unpadded")?,
            n_ctx_train: req_u("context_length").unwrap_or(0),
            n_embd: req_u("embedding_length")?,
            n_layer,
            n_head: uniform("attention.head_count")?,
            n_head_kv: uniform("attention.head_count_kv")?,
            head_dim,
            f_norm_rms_eps: req_f("attention.layer_norm_rms_epsilon")?,
            f_qk_clip: req_f("attention.qk_clip")?,
            n_relative: req_u("attention.relative_length")?,
            n_relative_extent: req_u("attention.relative_extent")?,
            f_relative_clip: req_f("attention.relative_clip")?,
            n_log_scale_floor: req_u("attention.log_scale_floor")?,
            f_log_scale_alpha: req_f("attention.log_scale_alpha")?,
            n_swa: req_u("attention.sliding_window")?,
            swa,
            n_conv: req_u("shortconv.l_cache")?,
            attn_res_block: req_u("attn_res.block_size")?,
            n_expert: req_u("expert_count")?,
            n_expert_used: uniform("expert_used_count")?,
            n_ff_exp: uniform("expert_feed_forward_length")?,
            situ_beta: req_f("activation.situ_beta")?,
            situ_linear_beta: req_f("activation.situ_linear_beta")?,
            expert_weights_scale: g.meta_f32(&key("expert_weights_scale")).unwrap_or(0.0),
            f_final_logit_softcapping: g.meta_f32(&key("final_logit_softcapping")).unwrap_or(0.0),
            loop_start: req_u("loop.start")?,
            loop_end: req_u("loop.end")?,
            n_passes: req_u("loop.count")?,
            gate_rank: req_u("loop.gate_rank")?,
            eos_token_id: g.meta_u32("tokenizer.ggml.eos_token_id"),
        };
        if g.meta_bool(&key("loop.varying")).unwrap_or(false) {
            return Err(ModelError::Unsupported("loop.varying = true".into()));
        }
        let vd = uniform("attention.value_length")?;
        if vd != head_dim {
            return Err(ModelError::Unsupported("key_length != value_length".into()));
        }
        hp.validate()?;
        Ok(hp)
    }

    /// The checks of `load_arch_hparams` (both levels) that apply here.
    fn validate(&self) -> Result<(), ModelError> {
        let bad = |m: &str| Err(ModelError::Unsupported(format!("inkling2_loop: {m}")));
        if self.swa.len() != self.n_layer {
            return bad("sliding_window_pattern length != block_count");
        }
        if self.n_relative == 0 || self.n_relative_extent == 0 || self.n_swa == 0 || self.attn_res_block == 0 {
            return bad("zero relative length, extent, window or block size");
        }
        if self.n_log_scale_floor == 0 || self.n_conv < 2 || self.n_conv > 64 {
            return bad("log_scale_floor or shortconv.l_cache out of range");
        }
        if self.n_vocab == 0 || self.n_vocab > self.n_vocab_padded {
            return bad("vocabulary sizes");
        }
        for v in [self.f_norm_rms_eps, self.f_qk_clip, self.f_relative_clip, self.situ_beta, self.situ_linear_beta] {
            if !v.is_finite() || v <= 0.0 {
                return bad("norm, clip and activation parameters must be finite and positive");
            }
        }
        if !self.f_log_scale_alpha.is_finite() || self.f_log_scale_alpha < 0.0 {
            return bad("log_scale_alpha");
        }
        if self.n_head_kv == 0 || !self.n_head.is_multiple_of(self.n_head_kv) {
            return bad("head_count not a multiple of head_count_kv");
        }
        if self.n_expert_used == 0 || self.n_expert_used > self.n_expert || self.n_ff_exp == 0 {
            return bad("expert counts");
        }
        let b = self.attn_res_block;
        if self.n_passes < 2
            || self.gate_rank == 0
            || self.loop_start == 0
            || self.loop_start >= self.loop_end
            || self.loop_end > self.n_layer
            || !self.loop_start.is_multiple_of(b)
            || !self.loop_end.is_multiple_of(b)
        {
            return bad("loop core, pass count or gate rank");
        }
        Ok(())
    }

    /// Layer *visits* per token: prelude + passes x core + coda (48). Each
    /// visit is a cache slot with its own key/value cache and conv state.
    pub fn n_slot(&self) -> usize {
        self.n_layer + (self.n_passes - 1) * (self.loop_end - self.loop_start)
    }

    /// Physical layer of cache slot `slot` (`layer_phys` upstream).
    pub fn slot_phys(&self, slot: usize) -> usize {
        if slot < self.n_layer {
            slot
        } else {
            self.loop_start + (slot - self.n_layer) % (self.loop_end - self.loop_start)
        }
    }

    /// Cache slot of physical layer `il` in pass `pass` (passes > 0 only exist for core layers).
    pub fn slot_of(&self, il: usize, pass: usize) -> usize {
        if pass == 0 {
            il
        } else {
            self.n_layer + (pass - 1) * (self.loop_end - self.loop_start) + (il - self.loop_start)
        }
    }

    pub fn is_swa(&self, il: usize) -> bool {
        self.swa[il]
    }

    /// Distances with a learned bias: the window on sliding layers, the
    /// relative extent on full-attention layers.
    pub fn extent(&self, il: usize) -> usize {
        if self.is_swa(il) {
            self.n_swa
        } else {
            self.n_relative_extent
        }
    }

    /// Width of K (and of V) per token: `n_head_kv * head_dim` (1024).
    pub fn n_embd_kv(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Width of the attention output before `attn_output` (3072).
    pub fn n_embd_attn(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// Conv channels per slot: K, V, attention output, FFN output (6656).
    pub fn n_conv_channels(&self) -> usize {
        2 * self.n_embd_kv() + 2 * self.n_embd
    }

    /// Log scale of the full-attention q and r at position `pos`:
    /// `1 + alpha * ln(max(1, (pos + 1) / floor))`.
    pub fn tau(&self, pos: usize) -> f32 {
        let x = ((pos as f32 + 1.0) * (1.0 / self.n_log_scale_floor as f32)).max(1.0);
        self.f_log_scale_alpha * x.ln() + 1.0
    }
}

#[cfg(test)]
#[path = "hparams_tests.rs"]
mod tests;
