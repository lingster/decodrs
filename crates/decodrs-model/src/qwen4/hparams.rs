//! Hyper-parameters of a `qwen4exp` GGUF, read as upstream llama.cpp's
//! `llama_model_qwen4exp::load_arch_hparams` reads them (and with the same
//! checks), plus the generic keys every architecture has.

use decodrs_gguf::GgufFile;

use crate::hparams::ModelError;

pub const ARCH: &str = "qwen4exp";

/// The n-gram hash embedding ("PLE") constants.
#[derive(Clone, Debug, PartialEq)]
pub struct PleParams {
    /// The one block the embedding enters (before its token mixer).
    pub layer: usize,
    /// Longest n-gram (3): heads hash 2-grams .. n-grams.
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    /// Depthwise conv taps (4); the dilation is `ngram_size`.
    pub conv_kernel: usize,
    /// Token that resets the window (and stands in for absent predecessors).
    pub eos: u32,
    pub image_token: u32,
    /// Row width of the table (160); `n_heads * head_dim == n_embd`.
    pub head_dim: usize,
    /// One odd 64-bit multiplier per window slot, slot 0 = the current token.
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl PleParams {
    pub fn n_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }
    /// Tokens of conv history: `(kernel - 1) * dilation`.
    pub fn conv_hist(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram_size
    }
}

#[derive(Clone, Debug)]
pub struct Qwen4Hparams {
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_freq_base: f32,
    pub rope_sections: [u32; 4],
    pub eps: f32,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    /// 0 or 1 = unscaled.
    pub expert_weights_scale: f32,
    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_n_group: usize,
    pub ssm_dt_rank: usize,
    /// Hyper-connection streams (4) and low rank (320).
    pub hc: usize,
    pub hc_low_rank: usize,
    pub idx_n_head: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,
    /// Indexer key pool (compress ratio) of each block; 0 = dense attention.
    pub compress: Vec<usize>,
    pub recurrent: Vec<bool>,
    pub ple: Option<PleParams>,
    /// Number of built-in NextN / MTP prediction layers (`blk.n_layer .. blk.n_layer + nextn`).
    pub nextn_predict_layers: usize,
    /// Indexer compress ratio for the built-in MTP layer (0 = dense attention).
    pub mtp_compress: usize,
}

fn key<T>(v: Option<T>, k: &str) -> Result<T, ModelError> {
    v.ok_or_else(|| ModelError::MissingKey(k.into()))
}

fn nonzero(v: usize, k: &str) -> Result<usize, ModelError> {
    if v == 0 {
        return Err(ModelError::Unsupported(format!("{k} must be greater than zero")));
    }
    Ok(v)
}

impl Qwen4Hparams {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        let arch = crate::hparams::architecture(g)?;
        if arch != ARCH {
            return Err(ModelError::Unsupported(format!("architecture {arch}, expected {ARCH}")));
        }
        let u = |k: &str| -> Result<usize, ModelError> {
            let k = format!("{ARCH}.{k}");
            key(g.meta_u64(&k), &k).map(|v| v as usize)
        };
        let u_or = |k: &str, d: usize| g.meta_u64(&format!("{ARCH}.{k}")).map_or(d, |v| v as usize);
        let arr = |k: &str| -> Result<Vec<i64>, ModelError> {
            let k = format!("{ARCH}.{k}");
            key(g.meta_i64_array(&k), &k)
        };
        let nextn_predict_layers = u_or("nextn_predict_layers", 0);
        let n_layer = u("block_count")?.saturating_sub(nextn_predict_layers); // MTP blocks: drafting only
        let n_embd = u("embedding_length")?;
        let n_vocab = g
            .tensor("token_embd.weight")
            .map(|t| t.dims[1] as usize)
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?;

        let secs = arr("rope.dimension_sections")?;
        if secs.len() < 4 {
            return Err(ModelError::Unsupported("rope.dimension_sections needs 4 entries".into()));
        }
        let mut rope_sections = [0u32; 4];
        for (d, &s) in rope_sections.iter_mut().zip(&secs) {
            *d = s as u32;
        }

        let (compress, mtp_compress) = match g.meta_i64_array(&format!("{ARCH}.attention.compress_ratios")) {
            Some(v) if v.len() >= n_layer => {
                let c: Vec<usize> = v.iter().take(n_layer).map(|&x| x as usize).collect();
                let mc = v.get(n_layer).map(|&x| x as usize).unwrap_or_else(|| c.iter().copied().find(|&r| r != 0).unwrap_or(0));
                (c, mc)
            }
            Some(v) => return Err(ModelError::Unsupported(format!("compress_ratios has {} entries", v.len()))),
            None => match g.meta_u64(&format!("{ARCH}.attention.compress_ratios")) {
                Some(r) => (vec![r as usize; n_layer], r as usize),
                None => (vec![0; n_layer], 0),
            },
        };
        let recurrent = match g.meta_i64_array(&format!("{ARCH}.attention.recurrent_layers")) {
            Some(v) if v.len() >= n_layer => v.iter().take(n_layer).map(|&x| x != 0).collect(),
            _ => {
                let interval = nonzero(u_or("full_attention_interval", 4), "full_attention_interval")?;
                (0..n_layer).map(|i| (i + 1) % interval != 0).collect()
            }
        };

        let hp = Qwen4Hparams {
            n_vocab,
            n_embd,
            n_layer,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            n_rot: u("rope.dimension_count")?,
            rope_freq_base: key(g.meta_f32(&format!("{ARCH}.rope.freq_base")), "rope.freq_base")?,
            rope_sections,
            eps: key(g.meta_f32(&format!("{ARCH}.attention.layer_norm_rms_epsilon")), "layer_norm_rms_epsilon")?,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            n_ff_exp: u("expert_feed_forward_length")?,
            n_ff_shexp: u("expert_shared_feed_forward_length")?,
            expert_weights_scale: g.meta_f32(&format!("{ARCH}.expert_weights_scale")).unwrap_or(0.0),
            ssm_d_conv: nonzero(u("ssm.conv_kernel")?, "ssm.conv_kernel")?,
            ssm_d_inner: nonzero(u("ssm.inner_size")?, "ssm.inner_size")?,
            ssm_d_state: nonzero(u("ssm.state_size")?, "ssm.state_size")?,
            ssm_n_group: nonzero(u("ssm.group_count")?, "ssm.group_count")?,
            ssm_dt_rank: nonzero(u("ssm.time_step_rank")?, "ssm.time_step_rank")?,
            hc: u("hyper_connection.count")?,
            hc_low_rank: nonzero(u("hyper_connection.low_rank")?, "hyper_connection.low_rank")?,
            idx_n_head: nonzero(u("attention.indexer.head_count")?, "indexer.head_count")?,
            idx_head_dim: nonzero(u("attention.indexer.key_length")?, "indexer.key_length")?,
            idx_top_k: nonzero(u("attention.indexer.top_k")?, "indexer.top_k")?,
            compress,
            recurrent,
            ple: read_ple(g)?,
            nextn_predict_layers,
            mtp_compress,
        };
        hp.validate()?;
        Ok(hp)
    }

    fn validate(&self) -> Result<(), ModelError> {
        let bad = |m: String| Err(ModelError::Unsupported(m));
        if self.hc <= 1 {
            return bad(format!("hyper_connection.count must be greater than one, got {}", self.hc));
        }
        if self.head_dim * self.n_head > 0 && self.n_head % self.n_head_kv != 0 {
            return bad("n_head not a multiple of n_head_kv".into());
        }
        if self.ssm_dt_rank % self.ssm_n_group != 0 || self.ssm_d_state * self.ssm_dt_rank != self.ssm_d_inner {
            return bad("recurrent head geometry".into());
        }
        let ratios: Vec<usize> = self.compress.iter().copied().filter(|&r| r != 0).collect();
        if let Some(&r) = ratios.first() {
            if ratios.iter().any(|&x| x != r) || r == 1 || self.idx_top_k % r != 0 {
                return bad(format!("compress ratios {ratios:?} with top_k {}", self.idx_top_k));
            }
        }
        for il in 0..self.n_layer {
            if self.compress[il] != 0 && self.recurrent[il] {
                return bad(format!("block {il}: compressed indexer on a recurrent block"));
            }
        }
        if let Some(p) = &self.ple {
            if !self.recurrent[p.layer] {
                return bad(format!("PLE layer {} is not a linear attention layer", p.layer));
            }
            if p.n_heads() * p.head_dim != self.n_embd {
                return bad("PLE heads x head_dim != n_embd".into());
            }
        }
        Ok(())
    }

    /// Indexer key pool of the model (the one non-zero compress ratio), 0 if none.
    pub fn kpool(&self) -> usize {
        self.compress.iter().copied().find(|&r| r != 0).unwrap_or(0)
    }
    pub fn hc_dim(&self) -> usize {
        self.hc * self.n_embd
    }
    /// Recurrent blocks: key heads (16), value heads (48), head size (128).
    pub fn gdn_k_heads(&self) -> usize {
        self.ssm_n_group
    }
    pub fn gdn_v_heads(&self) -> usize {
        self.ssm_dt_rank
    }
    pub fn gdn_head_dim(&self) -> usize {
        self.ssm_d_state
    }
    pub fn gdn_key_dim(&self) -> usize {
        self.ssm_n_group * self.ssm_d_state
    }
    /// Conv channels `[q | k | v]` (10240).
    pub fn gdn_conv_dim(&self) -> usize {
        2 * self.gdn_key_dim() + self.ssm_d_inner
    }
}

fn read_ple(g: &GgufFile) -> Result<Option<PleParams>, ModelError> {
    let k = |s: &str| format!("{ARCH}.{s}");
    let Some(layers) = g.meta_i64_array(&k("ple.layers")) else { return Ok(None) };
    if layers.is_empty() {
        return Ok(None);
    }
    if layers.len() != 1 {
        return Err(ModelError::Unsupported(format!("{} PLE layers, only one is supported", layers.len())));
    }
    let u = |s: &str| key(g.meta_u64(&k(s)), &k(s)).map(|v| v as usize);
    let arr = |s: &str| key(g.meta_i64_array(&k(s)), &k(s)).map(|v| v.iter().map(|&x| x as u64).collect::<Vec<u64>>());
    let eos = u("ple.eos_token_id")? as u32;
    let p = PleParams {
        layer: layers[0] as usize,
        ngram_size: u("ple.ngram_size")?,
        heads_per_ngram: u("ple.heads_per_ngram")?,
        conv_kernel: nonzero(u("ple.conv_kernel")?, "ple.conv_kernel")?,
        eos,
        image_token: g.meta_u64(&k("ple.image_token_id")).map_or(0, |v| v as u32),
        head_dim: nonzero(u("embedding_length_per_layer_input")?, "embedding_length_per_layer_input")?,
        multipliers: arr("ple.layer_multipliers")?,
        head_offsets: arr("ple.head_offsets")?,
        head_vocab_sizes: arr("ple.head_vocab_sizes")?,
    };
    let nh = p.n_heads();
    if p.ngram_size < 2 || nh == 0 || p.multipliers.len() < p.ngram_size || p.head_offsets.len() < nh || p.head_vocab_sizes.len() < nh {
        return Err(ModelError::Unsupported("PLE metadata arrays too short".into()));
    }
    for h in 0..nh {
        let (o, v) = (p.head_offsets[h], p.head_vocab_sizes[h]);
        if v == 0 || o + v > i32::MAX as u64 {
            return Err(ModelError::Unsupported(format!("PLE head {h} range does not fit the int32 row index")));
        }
    }
    Ok(Some(p))
}

#[cfg(test)]
impl Qwen4Hparams {
    /// A small geometry for unit tests (no file behind it).
    pub fn tiny() -> Self {
        Qwen4Hparams {
            n_vocab: 32,
            n_embd: 8,
            n_layer: 4,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 8,
            n_rot: 4,
            rope_freq_base: 10000.0,
            rope_sections: [1, 1, 0, 0],
            eps: 1e-6,
            n_expert: 4,
            n_expert_used: 2,
            n_ff_exp: 8,
            n_ff_shexp: 8,
            expert_weights_scale: 0.0,
            ssm_d_conv: 4,
            ssm_d_inner: 8,
            ssm_d_state: 4,
            ssm_n_group: 1,
            ssm_dt_rank: 2,
            hc: 2,
            hc_low_rank: 4,
            idx_n_head: 2,
            idx_head_dim: 4,
            idx_top_k: 8,
            compress: vec![0, 0, 0, 4],
            recurrent: vec![true, true, true, false],
            ple: None,
            nextn_predict_layers: 0,
            mtp_compress: 4,
        }
    }
}
