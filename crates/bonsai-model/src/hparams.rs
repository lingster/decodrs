//! Hyper-parameters of a `qwen35` GGUF, read the way the fork's
//! `llama_model_qwen35::load_arch_hparams` reads them.

use std::collections::{HashMap, HashSet};
use std::fmt;

use bonsai_gguf::GgufFile;

/// Errors from loading or validating a model.
#[derive(Debug)]
pub enum ModelError {
    Gguf(bonsai_gguf::Error),
    /// A required metadata key is absent or has the wrong type.
    MissingKey(String),
    /// A required tensor is absent.
    MissingTensor(String),
    /// Metadata / tensor shapes that this implementation does not support.
    Unsupported(String),
    /// The compute backend failed or is too small (device forward pass only).
    Device(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::Gguf(e) => write!(f, "{e}"),
            ModelError::MissingKey(k) => write!(f, "missing or mistyped GGUF key '{k}'"),
            ModelError::MissingTensor(t) => write!(f, "missing tensor '{t}'"),
            ModelError::Unsupported(m) => write!(f, "unsupported model: {m}"),
            ModelError::Device(m) => write!(f, "device: {m}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<bonsai_gguf::Error> for ModelError {
    fn from(e: bonsai_gguf::Error) -> Self {
        ModelError::Gguf(e)
    }
}

/// The `prism.hadamard.*` weight-folding description (see crate docs,
/// "Hadamard folding").
#[derive(Clone, Debug)]
pub struct Hadamard {
    /// Side of the Walsh–Hadamard block (1024). Every folded weight's input
    /// width is a multiple of it.
    pub block_size: usize,
    /// ±1 sign vector per input width (`5120`, `6144`, `17408`).
    pub signs: HashMap<usize, Vec<f32>>,
    /// Weights whose *input activation* must be transformed before the matmul.
    pub weight_names: HashSet<String>,
    /// Lookup tables that store latent rows; the transform is applied to the
    /// looked-up row instead (`token_embd.weight`).
    pub inverse_weight_names: HashSet<String>,
    /// `ssm_out` inputs are permuted from tiled to grouped head order first.
    pub gdn_v_grouped: bool,
}

/// Model hyper-parameters. Field names follow llama.cpp where one exists.
#[derive(Clone, Debug)]
pub struct Hparams {
    /// `general.architecture` (must be `qwen35`).
    pub arch: String,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    /// Residual stream width (5120).
    pub n_embd: usize,
    /// Trunk layers that the main forward pass runs (64).
    pub n_layer: usize,
    /// `block_count` in the file: trunk + MTP/NextN blocks (65).
    pub n_layer_all: usize,
    /// Trailing MTP/NextN draft-head blocks (1). Not executed here.
    pub n_layer_nextn: usize,
    /// FFN hidden width (17408).
    pub n_ff: usize,
    /// Attention query heads (24).
    pub n_head: usize,
    /// Attention key/value heads (4); query head `h` reads kv head `h / (n_head / n_head_kv)`.
    pub n_head_kv: usize,
    /// Per-head key width (256).
    pub n_embd_head_k: usize,
    /// Per-head value width (256).
    pub n_embd_head_v: usize,
    /// Number of leading per-head dims RoPE rotates (64).
    pub n_rot: usize,
    /// M-RoPE sections `[t, h, w, e]` = `[11, 11, 10, 0]`.
    pub rope_sections: [usize; 4],
    /// RoPE base (1e7).
    pub rope_freq_base: f32,
    /// eps of every RMS norm and of the delta-net L2 norm (1e-6).
    pub f_norm_rms_eps: f32,
    /// Causal conv kernel length (4).
    pub ssm_d_conv: usize,
    /// Delta-net value width = `ssm_dt_rank * ssm_d_state` (6144).
    pub ssm_d_inner: usize,
    /// Delta-net head dim, both key and value (128).
    pub ssm_d_state: usize,
    /// Delta-net value heads (48).
    pub ssm_dt_rank: usize,
    /// Delta-net key heads (16).
    pub ssm_n_group: usize,
    /// Every `full_attention_interval`-th layer is full attention (4).
    pub full_attention_interval: usize,
    /// `recurrent[il]`: layer `il` is a gated-delta-net layer (else full attention).
    pub recurrent: Vec<bool>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    /// `tokenizer.ggml.add_bos_token` (false for this model).
    pub add_bos_token: bool,
    pub hadamard: Option<Hadamard>,
}

impl Hparams {
    /// Read and validate the hyper-parameters.
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        let arch = g
            .meta_str("general.architecture")
            .ok_or_else(|| ModelError::MissingKey("general.architecture".into()))?
            .to_string();
        if arch != "qwen35" {
            return Err(ModelError::Unsupported(format!(
                "architecture '{arch}' (only qwen35 is implemented)"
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

        let n_embd = req_u("embedding_length")?;
        let n_layer_all = req_u("block_count")?;
        let n_layer_nextn = opt_u("nextn_predict_layers").unwrap_or(0);
        if n_layer_nextn >= n_layer_all {
            return Err(ModelError::Unsupported(
                "nextn_predict_layers >= block_count".into(),
            ));
        }
        let n_layer = n_layer_all - n_layer_nextn;
        let n_head = req_u("attention.head_count")?;
        let n_head_kv = opt_u("attention.head_count_kv").unwrap_or(n_head);
        let n_embd_head_k = opt_u("attention.key_length").unwrap_or(n_embd / n_head);
        let n_embd_head_v = opt_u("attention.value_length").unwrap_or(n_embd / n_head);
        let n_rot = opt_u("rope.dimension_count").unwrap_or(n_embd_head_k);

        let mut rope_sections = [0usize; 4];
        let sec_key = key("rope.dimension_sections");
        let secs = g
            .meta_i64_array(&sec_key)
            .ok_or(ModelError::MissingKey(sec_key))?;
        for (dst, &s) in rope_sections.iter_mut().zip(secs.iter()) {
            *dst = s as usize;
        }

        let eps_key = key("attention.layer_norm_rms_epsilon");
        let f_norm_rms_eps = g
            .meta_f32(&eps_key)
            .ok_or(ModelError::MissingKey(eps_key))?;

        let full_attention_interval = opt_u("full_attention_interval").unwrap_or(4);
        let recurrent: Vec<bool> = match g.meta_i64_array(&key("attention.recurrent_layers")) {
            Some(v) if v.len() >= n_layer => v[..n_layer].iter().map(|&b| b != 0).collect(),
            _ => (0..n_layer)
                .map(|i| (i + 1) % full_attention_interval != 0)
                .collect(),
        };

        let tok_embd = g
            .tensor("token_embd.weight")
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?;
        if tok_embd.dims.len() != 2 || tok_embd.dims[0] as usize != n_embd {
            return Err(ModelError::Unsupported("token_embd.weight shape".into()));
        }

        let hp = Hparams {
            arch: arch.clone(),
            n_vocab: tok_embd.dims[1] as usize,
            n_ctx_train: opt_u("context_length").unwrap_or(0),
            n_embd,
            n_layer,
            n_layer_all,
            n_layer_nextn,
            n_ff: req_u("feed_forward_length")?,
            n_head,
            n_head_kv,
            n_embd_head_k,
            n_embd_head_v,
            n_rot,
            rope_sections,
            rope_freq_base: g.meta_f32(&key("rope.freq_base")).unwrap_or(10000.0),
            f_norm_rms_eps,
            ssm_d_conv: req_u("ssm.conv_kernel")?,
            ssm_d_inner: req_u("ssm.inner_size")?,
            ssm_d_state: req_u("ssm.state_size")?,
            ssm_dt_rank: req_u("ssm.time_step_rank")?,
            ssm_n_group: req_u("ssm.group_count")?,
            full_attention_interval,
            recurrent,
            bos_token_id: g.meta_u32("tokenizer.ggml.bos_token_id"),
            eos_token_id: g.meta_u32("tokenizer.ggml.eos_token_id"),
            add_bos_token: g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
            hadamard: read_hadamard(g)?,
        };
        hp.validate(g)?;
        Ok(hp)
    }

    fn validate(&self, g: &GgufFile) -> Result<(), ModelError> {
        let bad = |m: String| Err(ModelError::Unsupported(m));
        if self.n_embd_head_k != self.n_embd_head_v {
            return bad("key_length != value_length".into());
        }
        if !self.n_head.is_multiple_of(self.n_head_kv) {
            return bad("head_count not a multiple of head_count_kv".into());
        }
        if !self.n_rot.is_multiple_of(2) || self.n_rot > self.n_embd_head_k {
            return bad(format!("rope.dimension_count {}", self.n_rot));
        }
        if self.rope_sections.iter().sum::<usize>() * 2 != self.n_rot {
            // The interleaved M-RoPE reduces to plain 1-D RoPE for text only
            // when the sections tile the rotated half exactly.
            return bad(format!(
                "rope sections {:?} do not cover n_rot/2 = {}",
                self.rope_sections,
                self.n_rot / 2
            ));
        }
        if self.ssm_d_inner != self.ssm_dt_rank * self.ssm_d_state {
            return bad("ssm.inner_size != time_step_rank * state_size".into());
        }
        if !self.ssm_dt_rank.is_multiple_of(self.ssm_n_group) {
            return bad("ssm.time_step_rank not a multiple of ssm.group_count".into());
        }
        for key in [
            format!("{}.attention.scale", self.arch),
            format!("{}.rope.scaling.type", self.arch),
            format!("{}.rope.scaling.factor", self.arch),
        ] {
            if g.meta(&key).is_some() {
                return bad(format!("key '{key}' is present but not implemented"));
            }
        }
        if let Some(h) = &self.hadamard {
            if !h.block_size.is_power_of_two() {
                return bad("prism.hadamard.block_size is not a power of two".into());
            }
        }
        Ok(())
    }

    /// Layer `il` is a gated-delta-net ("linear attention") layer.
    pub fn is_recurrent(&self, il: usize) -> bool {
        self.recurrent[il]
    }

    /// Width of the attention output before `attn_output` (`n_head * head_dim`, 6144).
    pub fn n_embd_attn(&self) -> usize {
        self.n_head * self.n_embd_head_v
    }

    /// Width of one token's K (or V) cache row (`n_head_kv * head_dim`, 1024).
    pub fn n_embd_kv(&self) -> usize {
        self.n_head_kv * self.n_embd_head_k
    }

    /// Delta-net head dim (keys and values, 128).
    pub fn gdn_head_dim(&self) -> usize {
        self.ssm_d_state
    }

    /// Delta-net key (and query) heads (16).
    pub fn gdn_k_heads(&self) -> usize {
        self.ssm_n_group
    }

    /// Delta-net value heads (48).
    pub fn gdn_v_heads(&self) -> usize {
        self.ssm_dt_rank
    }

    /// Width of q (and of k) in the delta-net projection (2048).
    pub fn gdn_key_dim(&self) -> usize {
        self.ssm_d_state * self.ssm_n_group
    }

    /// Width of v in the delta-net projection (6144).
    pub fn gdn_value_dim(&self) -> usize {
        self.ssm_d_state * self.ssm_dt_rank
    }

    /// Conv channels = width of the `attn_qkv` output: `2 * key_dim + value_dim` (10240).
    pub fn gdn_conv_dim(&self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_value_dim()
    }

    /// Floats of conv state per recurrent layer: `(d_conv - 1) * conv_dim` (30720).
    pub fn conv_state_len(&self) -> usize {
        (self.ssm_d_conv - 1) * self.gdn_conv_dim()
    }

    /// Floats of delta-net state per recurrent layer: `v_heads * head_dim^2` (786432).
    pub fn gdn_state_len(&self) -> usize {
        self.gdn_v_heads() * self.gdn_head_dim() * self.gdn_head_dim()
    }
}

fn read_hadamard(g: &GgufFile) -> Result<Option<Hadamard>, ModelError> {
    let Some(version) = g.meta_u32("prism.hadamard.version") else {
        return Ok(None);
    };
    let bad = |m: String| Err(ModelError::Unsupported(m));
    if version != 1 {
        return bad(format!("prism.hadamard.version {version}"));
    }
    let req_s = |k: &str| {
        g.meta_str(k)
            .ok_or_else(|| ModelError::MissingKey(k.into()))
    };
    let block_size = g
        .meta_u32("prism.hadamard.block_size")
        .ok_or_else(|| ModelError::MissingKey("prism.hadamard.block_size".into()))?
        as usize;
    let transform = req_s("prism.hadamard.transform")?;
    if transform != "normalized-sylvester-walsh-hadamard" {
        return bad(format!("prism.hadamard.transform '{transform}'"));
    }
    let axis = req_s("prism.hadamard.axis")?;
    if axis != "input-last-dimension" {
        return bad(format!("prism.hadamard.axis '{axis}'"));
    }
    let weight_names: HashSet<String> = g
        .meta_str_array("prism.hadamard.weight_names")
        .ok_or_else(|| ModelError::MissingKey("prism.hadamard.weight_names".into()))?
        .iter()
        .cloned()
        .collect();
    let inverse_weight_names: HashSet<String> = g
        .meta_str_array("prism.hadamard.inverse_weight_names")
        .map(|v| v.iter().cloned().collect())
        .unwrap_or_default();

    let mut signs = HashMap::new();
    match req_s("prism.hadamard.sign_mode")? {
        "identity" => {}
        "explicit" => {
            let widths = g
                .meta_i64_array("prism.hadamard.sign_widths")
                .ok_or_else(|| ModelError::MissingKey("prism.hadamard.sign_widths".into()))?;
            let values = g
                .meta_i64_array("prism.hadamard.sign_values")
                .ok_or_else(|| ModelError::MissingKey("prism.hadamard.sign_values".into()))?;
            // sign_values is the concatenation of one vector per width, in order
            let mut off = 0usize;
            for &w in &widths {
                let w = w as usize;
                if w == 0 || !w.is_multiple_of(block_size) || off + w > values.len() {
                    return bad(format!("prism.hadamard sign width {w}"));
                }
                let v = &values[off..off + w];
                if v.iter().any(|&s| s != 1 && s != -1) {
                    return bad("prism.hadamard sign values must be +/-1".into());
                }
                signs.insert(w, v.iter().map(|&s| s as f32).collect());
                off += w;
            }
            if off != values.len() {
                return bad("prism.hadamard.sign_values length mismatch".into());
            }
        }
        other => return bad(format!("prism.hadamard.sign_mode '{other}'")),
    }

    Ok(Some(Hadamard {
        block_size,
        signs,
        weight_names,
        inverse_weight_names,
        gdn_v_grouped: g.meta_bool("prism.hadamard.gdn_v_grouped").unwrap_or(false),
    }))
}

/// Hyper-parameters of any supported architecture, dispatched on
/// `general.architecture`. Each architecture keeps its own loader:
/// [`Hparams::from_gguf`] (qwen35, unchanged) and
/// [`Gemma4Hparams::from_gguf`](crate::gemma4::Gemma4Hparams::from_gguf).
#[derive(Clone, Debug)]
pub enum ModelHparams {
    Qwen35(Hparams),
    Gemma4(crate::gemma4::Gemma4Hparams),
}

impl ModelHparams {
    /// The architectures [`ModelHparams::from_gguf`] accepts.
    pub const ARCHITECTURES: &'static [&'static str] = &["qwen35", "gemma4"];

    /// Read the hyper-parameters with the loader of the file's architecture.
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        let arch = g
            .meta_str("general.architecture")
            .ok_or_else(|| ModelError::MissingKey("general.architecture".into()))?;
        match arch {
            "qwen35" => Ok(ModelHparams::Qwen35(Hparams::from_gguf(g)?)),
            "gemma4" => Ok(ModelHparams::Gemma4(
                crate::gemma4::Gemma4Hparams::from_gguf(g)?,
            )),
            other => Err(ModelError::Unsupported(format!(
                "architecture '{other}' (implemented: {})",
                Self::ARCHITECTURES.join(", ")
            ))),
        }
    }

    /// `general.architecture`.
    pub fn arch(&self) -> &str {
        match self {
            ModelHparams::Qwen35(h) => &h.arch,
            ModelHparams::Gemma4(h) => &h.arch,
        }
    }

    pub fn n_vocab(&self) -> usize {
        match self {
            ModelHparams::Qwen35(h) => h.n_vocab,
            ModelHparams::Gemma4(h) => h.n_vocab,
        }
    }
}
