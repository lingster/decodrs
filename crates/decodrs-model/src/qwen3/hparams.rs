//! Hyper-parameters of a `qwen3` GGUF, read the way upstream llama.cpp's
//! `llama_model_qwen3::load_arch_hparams` (and the generic loader) reads them.

use decodrs_gguf::GgufFile;

use crate::hparams::ModelError;

/// The architecture string this module implements.
pub const ARCH: &str = "qwen3";

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3Hparams {
    /// Rows of `token_embd` (151936 on Qwen3-0.6B).
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    /// Residual width (1024).
    pub n_embd: usize,
    pub n_layer: usize,
    /// Query heads (16) and key/value heads (8); query head `h` reads kv head `h / (n_head / n_head_kv)`.
    pub n_head: usize,
    pub n_head_kv: usize,
    /// Head width of q, k and v (128); RoPE rotates all of it.
    pub head_dim: usize,
    /// FFN hidden width (3072).
    pub n_ff: usize,
    pub f_norm_rms_eps: f32,
    pub rope_freq_base: f32,
    /// `output.weight` is absent: the head is `token_embd` (tied).
    pub tied_output: bool,
    pub eos_token_id: Option<u32>,
}

impl Qwen3Hparams {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        let arch = g.meta_str("general.architecture").ok_or_else(|| ModelError::MissingKey("general.architecture".into()))?;
        if arch != ARCH {
            return Err(ModelError::Unsupported(format!("architecture '{arch}' is not {ARCH}")));
        }
        let key = |s: &str| format!("{ARCH}.{s}");
        let req_u = |s: &str| g.meta_u64(&key(s)).map(|v| v as usize).ok_or(ModelError::MissingKey(key(s)));
        let req_f = |s: &str| g.meta_f32(&key(s)).ok_or(ModelError::MissingKey(key(s)));
        let n_embd = req_u("embedding_length")?;
        let n_head = req_u("attention.head_count")?;
        let emb = g.tensor("token_embd.weight").ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?;
        let hp = Qwen3Hparams {
            n_vocab: emb.dims.get(1).copied().unwrap_or(0) as usize,
            n_ctx_train: req_u("context_length").unwrap_or(0),
            n_embd,
            n_layer: req_u("block_count")?,
            n_head,
            n_head_kv: req_u("attention.head_count_kv")?,
            head_dim: req_u("attention.key_length").unwrap_or(n_embd / n_head),
            n_ff: req_u("feed_forward_length")?,
            f_norm_rms_eps: req_f("attention.layer_norm_rms_epsilon")?,
            rope_freq_base: g.meta_f32(&key("rope.freq_base")).unwrap_or(10000.0),
            tied_output: g.tensor("output.weight").is_none(),
            eos_token_id: g.meta_u32("tokenizer.ggml.eos_token_id"),
        };
        let vd = req_u("attention.value_length").unwrap_or(hp.head_dim);
        if vd != hp.head_dim {
            return Err(ModelError::Unsupported("key_length != value_length".into()));
        }
        if let Some(r) = g.meta_u64(&key("rope.dimension_count")) {
            if r as usize != hp.head_dim {
                return Err(ModelError::Unsupported(format!("rope.dimension_count {r} != head dim {}", hp.head_dim)));
            }
        }
        if hp.n_head_kv == 0 || hp.n_head % hp.n_head_kv != 0 || hp.head_dim % 2 != 0 {
            return Err(ModelError::Unsupported("heads not a multiple of kv heads, or odd head dim".into()));
        }
        Ok(hp)
    }

    /// Width of all query heads (2048).
    pub fn n_embd_q(&self) -> usize {
        self.n_head * self.head_dim
    }

    /// Width of all key (or value) heads (1024).
    pub fn n_embd_kv(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Bytes of keys and values of one position over all layers, f16.
    pub fn kv_bytes_per_pos(&self) -> usize {
        self.n_layer * 2 * self.n_embd_kv() * 2
    }
}
