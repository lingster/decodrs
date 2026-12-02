//! Hyper-parameters of a `gemma4` GGUF, read the way llama.cpp reads them:
//! the generic part of `llama_model::load_hparams` (`src/llama-model.cpp`)
//! followed by `llama_model_gemma4::load_arch_hparams`
//! (`src/models/gemma4.cpp`). Defaults below are the reference's defaults,
//! including the surprising ones (see the field docs).

use bonsai_gguf::{GgufFile, MetaValue};

use crate::hparams::ModelError;

/// Model hyper-parameters of a `gemma4` file. Per-layer quantities are
/// resolved through the methods (`head_dim(il)`, `n_rot(il)`, ...) exactly as
/// `llama_hparams` resolves them.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4Hparams {
    /// `general.architecture` (`gemma4`).
    pub arch: String,
    /// Rows of `token_embd.weight` (262144).
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    /// Residual width (3840).
    pub n_embd: usize,
    /// `block_count` (48).
    pub n_layer: usize,
    /// FFN hidden width per layer (`feed_forward_length`, scalar or array; 15360).
    pub n_ff: Vec<usize>,
    /// Query heads per layer (`attention.head_count`, scalar or array; 16).
    pub n_head: Vec<usize>,
    /// Key/value heads per layer (`attention.head_count_kv`, scalar or array,
    /// default `n_head`; 8 on sliding-window layers, 1 on full layers).
    pub n_head_kv: Vec<usize>,
    /// Head dim of full-attention layers (`attention.key_length`, default
    /// `n_embd / n_head`; 512). K and V widths are equal (the reference
    /// refuses otherwise).
    pub head_dim_full: usize,
    /// Head dim of sliding-window layers (`attention.key_length_swa`,
    /// required by the gemma4 loader; 256).
    pub head_dim_swa: usize,
    /// Dims rotated by RoPE on full layers (`rope.dimension_count`, default
    /// `head_dim_full`; 512).
    pub n_rot_full: usize,
    /// Dims rotated by RoPE on sliding-window layers
    /// (`rope.dimension_count_swa`, default `n_rot_full`; 256).
    pub n_rot_swa: usize,
    /// RoPE base of full layers (`rope.freq_base`, default 1e4; 1e6). The
    /// server's `--rope-freq-base` would override it; the fixtures did not.
    pub rope_freq_base: f32,
    /// RoPE base of sliding-window layers (`rope.freq_base_swa`, default 1e4).
    pub rope_freq_base_swa: f32,
    /// Sliding window (`attention.sliding_window`, required; 1024): a
    /// query at position `p` sees keys at positions `p - n_swa < j <= p`.
    pub n_swa: usize,
    /// `is_swa[il]`: layer `il` is a sliding-window layer
    /// (`attention.sliding_window_pattern`, a bool per layer or one value for all).
    pub is_swa: Vec<bool>,
    /// eps of every RMS norm (`attention.layer_norm_rms_epsilon`; 1e-6).
    pub f_norm_rms_eps: f32,
    /// Scale of `q·k` in attention. Fixed to 1.0 by the gemma4 loader
    /// (q and k are RMS-normed instead of scaled by `1/sqrt(d)`).
    pub f_attention_scale: f32,
    /// `logits = c * tanh(logits / c)`; `final_logit_softcapping`, which the
    /// loader reads as optional with a default of **30** (not 0): a file
    /// without the key is still soft-capped. `None` only when the key is 0.
    pub final_logit_softcapping: Option<f32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    /// `tokenizer.ggml.add_bos_token` (true for this model).
    pub add_bos_token: bool,
}

/// llama.cpp's `get_key_or_arr`: a scalar applies to every layer, an array
/// gives one value per layer (and must have at least `n` entries).
fn key_or_arr(g: &GgufFile, key: &str, n: usize) -> Result<Option<Vec<i64>>, ModelError> {
    let Some(v) = g.meta(key) else {
        return Ok(None);
    };
    if let MetaValue::Array(a) = v {
        let vals = a
            .to_i64_vec()
            .ok_or_else(|| ModelError::MissingKey(key.into()))?;
        if vals.len() < n {
            return Err(ModelError::Unsupported(format!(
                "{key}: {} entries for {n} layers",
                vals.len()
            )));
        }
        Ok(Some(vals[..n].to_vec()))
    } else {
        let x = v
            .as_i64()
            .ok_or_else(|| ModelError::MissingKey(key.into()))?;
        Ok(Some(vec![x; n]))
    }
}

impl Gemma4Hparams {
    /// Read and validate the hyper-parameters of a `gemma4` file.
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        let arch = g
            .meta_str("general.architecture")
            .ok_or_else(|| ModelError::MissingKey("general.architecture".into()))?
            .to_string();
        if arch != "gemma4" {
            return Err(ModelError::Unsupported(format!(
                "architecture '{arch}' is not gemma4"
            )));
        }
        let key = |suffix: &str| format!("{arch}.{suffix}");
        let req_u = |suffix: &str| -> Result<usize, ModelError> {
            let k = key(suffix);
            g.meta_u64(&k)
                .map(|v| v as usize)
                .ok_or(ModelError::MissingKey(k))
        };
        let opt_u = |suffix: &str| g.meta_u64(&key(suffix)).map(|v| v as usize);
        let bad = |m: String| ModelError::Unsupported(m);

        let n_embd = req_u("embedding_length")?;
        let n_layer = req_u("block_count")?;
        let per_layer = |suffix: &str| -> Result<Option<Vec<usize>>, ModelError> {
            Ok(key_or_arr(g, &key(suffix), n_layer)?
                .map(|v| v.into_iter().map(|x| x.max(0) as usize).collect()))
        };
        let n_head = per_layer("attention.head_count")?
            .ok_or_else(|| ModelError::MissingKey(key("attention.head_count")))?;
        let n_head_kv = per_layer("attention.head_count_kv")?.unwrap_or_else(|| n_head.clone());
        let n_ff = per_layer("feed_forward_length")?
            .ok_or_else(|| ModelError::MissingKey(key("feed_forward_length")))?;
        // llama.cpp derives the defaults from layer 0's head count
        let n_head0 = n_head[0].max(1);
        let head_dim_full = opt_u("attention.key_length").unwrap_or(n_embd / n_head0);
        let head_dim_v_full = opt_u("attention.value_length").unwrap_or(n_embd / n_head0);
        let head_dim_swa = req_u("attention.key_length_swa")?;
        let head_dim_v_swa = req_u("attention.value_length_swa")?;
        let n_rot_full = opt_u("rope.dimension_count").unwrap_or(head_dim_full);
        let n_rot_swa = opt_u("rope.dimension_count_swa").unwrap_or(n_rot_full);
        if head_dim_full != head_dim_v_full || head_dim_swa != head_dim_v_swa {
            return Err(bad("gemma4 requires key_length == value_length".into()));
        }

        let is_swa: Vec<bool> = key_or_arr(g, &key("attention.sliding_window_pattern"), n_layer)?
            .ok_or_else(|| ModelError::MissingKey(key("attention.sliding_window_pattern")))?
            .into_iter()
            .map(|b| b != 0)
            .collect();

        let eps_key = key("attention.layer_norm_rms_epsilon");
        let f_norm_rms_eps = g
            .meta_f32(&eps_key)
            .ok_or(ModelError::MissingKey(eps_key))?;
        let softcap = g.meta_f32(&key("final_logit_softcapping")).unwrap_or(30.0);

        // Features of the gemma4 graph this implementation does not run.
        let n_embd_per_layer = req_u("embedding_length_per_layer_input")?;
        if n_embd_per_layer != 0 {
            return Err(bad(format!(
                "per-layer embeddings (embedding_length_per_layer_input = {n_embd_per_layer})"
            )));
        }
        if let Some(n) = opt_u("attention.shared_kv_layers") {
            if n != 0 {
                return Err(bad(format!(
                    "shared KV layers (attention.shared_kv_layers = {n})"
                )));
            }
        }
        if opt_u("expert_count").unwrap_or(0) != 0 {
            return Err(bad("mixture-of-experts layers".into()));
        }
        for k in [
            "rope.scaling.type",
            "rope.scaling.factor",
            "rope.scale_linear",
            "attention.scale",
        ] {
            if g.meta(&key(k)).is_some() {
                return Err(bad(format!(
                    "key '{}' is present but not implemented",
                    key(k)
                )));
            }
        }

        let tok_embd = g
            .tensor("token_embd.weight")
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?;
        if tok_embd.dims.len() != 2 || tok_embd.dims[0] as usize != n_embd {
            return Err(bad("token_embd.weight shape".into()));
        }

        let hp = Gemma4Hparams {
            arch: arch.clone(),
            n_vocab: tok_embd.dims[1] as usize,
            n_ctx_train: opt_u("context_length").unwrap_or(0),
            n_embd,
            n_layer,
            n_ff,
            n_head,
            n_head_kv,
            head_dim_full,
            head_dim_swa,
            n_rot_full,
            n_rot_swa,
            rope_freq_base: g.meta_f32(&key("rope.freq_base")).unwrap_or(10000.0),
            rope_freq_base_swa: g.meta_f32(&key("rope.freq_base_swa")).unwrap_or(10000.0),
            n_swa: req_u("attention.sliding_window")?,
            is_swa,
            f_norm_rms_eps,
            f_attention_scale: 1.0,
            final_logit_softcapping: (softcap != 0.0).then_some(softcap),
            bos_token_id: g.meta_u32("tokenizer.ggml.bos_token_id"),
            eos_token_id: g.meta_u32("tokenizer.ggml.eos_token_id"),
            add_bos_token: g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
        };
        hp.validate()?;
        Ok(hp)
    }

    fn validate(&self) -> Result<(), ModelError> {
        let bad = |m: String| Err(ModelError::Unsupported(m));
        if self.n_swa == 0 {
            return bad("attention.sliding_window = 0".into());
        }
        for il in 0..self.n_layer {
            let (nh, nkv) = (self.n_head[il], self.n_head_kv[il]);
            if nh == 0 || nkv == 0 || !nh.is_multiple_of(nkv) {
                return bad(format!("layer {il}: {nh} heads, {nkv} kv heads"));
            }
            let (hd, nr) = (self.head_dim(il), self.n_rot(il));
            if !nr.is_multiple_of(2) || nr > hd {
                return bad(format!("layer {il}: n_rot {nr} for head dim {hd}"));
            }
        }
        Ok(())
    }

    /// Layer `il` is a sliding-window layer (else full attention).
    pub fn is_swa(&self, il: usize) -> bool {
        self.is_swa[il]
    }

    /// Per-head width of Q, K and V in layer `il` (256 or 512).
    pub fn head_dim(&self, il: usize) -> usize {
        if self.is_swa(il) {
            self.head_dim_swa
        } else {
            self.head_dim_full
        }
    }

    /// Dims rotated by RoPE in layer `il` (NeoX pairing over the first `n_rot`).
    pub fn n_rot(&self, il: usize) -> usize {
        if self.is_swa(il) {
            self.n_rot_swa
        } else {
            self.n_rot_full
        }
    }

    /// RoPE base of layer `il` (`llama_model::get_rope_freq_base`).
    pub fn rope_base(&self, il: usize) -> f32 {
        if self.is_swa(il) {
            self.rope_freq_base_swa
        } else {
            self.rope_freq_base
        }
    }

    /// Width of Q and of the attention output in layer `il` (`n_head * head_dim`).
    pub fn n_embd_q(&self, il: usize) -> usize {
        self.n_head[il] * self.head_dim(il)
    }

    /// Width of one token's K (or V) cache row in layer `il` (`n_head_kv * head_dim`).
    pub fn n_embd_kv(&self, il: usize) -> usize {
        self.n_head_kv[il] * self.head_dim(il)
    }

    /// Factor applied to the looked-up token embedding: `sqrtf(n_embd)` in f32.
    pub fn embd_scale(&self) -> f32 {
        (self.n_embd as f32).sqrt()
    }

    /// Cache rows a layer must keep after `eval` so that the next token can
    /// attend: `n_swa - 1` for a sliding-window layer, all for a full layer.
    pub fn kv_keep(&self, il: usize) -> Option<usize> {
        self.is_swa(il).then_some(self.n_swa - 1)
    }
}
