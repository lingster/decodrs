//! Hyper-parameters of a `muse-glimmer` GGUF, read the way upstream
//! llama.cpp's `llama_model_muse_glimmer::load_arch_hparams` reads them.

use decodrs_gguf::GgufFile;

use crate::hparams::ModelError;

/// The `general.architecture` string this module implements.
pub const ARCH: &str = "muse-glimmer";

/// Post-attention and post-FFN RMS norm epsilon (hardcoded in llama.cpp `muse-glimmer.cpp`).
pub const POST_NORM_EPS: f32 = 1e-8;

#[derive(Clone, Debug, PartialEq)]
pub struct MuseHparams {
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub n_ff: usize,
    pub f_norm_rms_eps: f32,
    pub post_norm_eps: f32,
    pub rope_freq_base: f32,
    pub rope_freq_base_swa: f32,
    pub n_swa: usize,
    /// `is_swa[il]` is true for sliding-window layers (which also apply RoPE),
    /// false for full-attention layers (which are NoPE).
    pub is_swa: Vec<bool>,
    pub f_logit_scale: f32,
    pub f_final_logit_softcapping: f32,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub add_bos_token: bool,
}

impl MuseHparams {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        let arch = g
            .meta_str("general.architecture")
            .ok_or_else(|| ModelError::MissingKey("general.architecture".into()))?;
        if arch != ARCH {
            return Err(ModelError::Unsupported(format!(
                "architecture '{arch}' is not {ARCH}"
            )));
        }
        let key = |s: &str| format!("{ARCH}.{s}");
        let req_u = |s: &str| {
            g.meta_u64(&key(s))
                .map(|v| v as usize)
                .ok_or_else(|| ModelError::MissingKey(key(s)))
        };
        let req_f = |s: &str| g.meta_f32(&key(s)).ok_or_else(|| ModelError::MissingKey(key(s)));

        let n_embd = req_u("embedding_length")?;
        let n_layer = req_u("block_count")?;
        let n_head = req_u("attention.head_count")?;
        let n_head_kv = req_u("attention.head_count_kv")?;
        let head_dim = req_u("attention.key_length").unwrap_or(n_embd / n_head);
        let vd = req_u("attention.value_length").unwrap_or(head_dim);
        if vd != head_dim {
            return Err(ModelError::Unsupported("key_length != value_length".into()));
        }
        let n_rot = req_u("rope.dimension_count").unwrap_or(head_dim);
        if n_rot != head_dim {
            return Err(ModelError::Unsupported(format!(
                "rope.dimension_count {n_rot} != head_dim {head_dim}"
            )));
        }
        if n_head_kv == 0 || n_head % n_head_kv != 0 || head_dim % 2 != 0 {
            return Err(ModelError::Unsupported(
                "heads not a multiple of kv heads, or odd head_dim".into(),
            ));
        }

        let emb = g
            .tensor("token_embd.weight")
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?;
        let n_vocab = emb.dims.get(1).copied().unwrap_or(0) as usize;

        let rope_freq_base = g.meta_f32(&key("rope.freq_base")).unwrap_or(500000.0);
        let rope_freq_base_swa = g
            .meta_f32(&key("rope.freq_base_swa"))
            .unwrap_or(rope_freq_base);
        let n_swa = req_u("attention.sliding_window")?;

        let is_swa: Vec<bool> = match g.meta_i64_array(&key("attention.sliding_window_pattern")) {
            Some(v) if v.len() >= n_layer => v[..n_layer].iter().map(|&b| b != 0).collect(),
            _ => (0..n_layer).map(|i| (i + 1) % 4 != 0).collect(),
        };

        Ok(MuseHparams {
            n_vocab,
            n_ctx_train: req_u("context_length").unwrap_or(0),
            n_embd,
            n_layer,
            n_head,
            n_head_kv,
            head_dim,
            n_rot,
            n_ff: req_u("feed_forward_length")?,
            f_norm_rms_eps: req_f("attention.layer_norm_rms_epsilon")?,
            post_norm_eps: POST_NORM_EPS,
            rope_freq_base,
            rope_freq_base_swa,
            n_swa,
            is_swa,
            f_logit_scale: req_f("logit_scale")?,
            f_final_logit_softcapping: g
                .meta_f32(&key("final_logit_softcapping"))
                .unwrap_or(0.0),
            bos_token_id: g.meta_u32("tokenizer.ggml.bos_token_id"),
            eos_token_id: g.meta_u32("tokenizer.ggml.eos_token_id"),
            add_bos_token: g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
        })
    }

    pub fn n_embd_q(&self) -> usize {
        self.n_head * self.head_dim
    }

    pub fn n_embd_kv(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Bytes of keys and values of one position over all layers, f16.
    pub fn kv_bytes_per_pos(&self) -> usize {
        self.n_layer * 2 * self.n_embd_kv() * 2
    }
}
