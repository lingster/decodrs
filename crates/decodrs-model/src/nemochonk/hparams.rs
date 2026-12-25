//! Hyper-parameters of a `nemochonk` GGUF, mirroring upstream llama.cpp's
//! `llama_model_nemochonk::load_arch_hparams`.

use decodrs_gguf::GgufFile;

use crate::hparams::ModelError;

pub const ARCH: &str = "nemochonk";

/// Softcap limit applied before ReLU² (`relu(16 * tanh(x / 16))^2`).
pub const RELU_CLAMP: f32 = 16.0;
/// Number of Householder DeltaNet sub-steps per token.
pub const HOUSEHOLDER_COUNT: usize = 3;
/// Number of static hyper-connection streams.
pub const HC_STREAMS: usize = 3;
/// GDN L2-norm epsilon (hardcoded `1e-6f` in `nemochonk.cpp`).
pub const GDN_L2_EPS: f32 = 1e-6;

#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkHparams {
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_layer_nextn: usize,
    pub n_head: usize,
    pub head_dim: usize,
    /// Per-layer KV head count (`0` => recurrent GDP layer, `1` => MQA attention layer).
    pub n_head_kv: Vec<usize>,
    /// Per-layer dense FFN width (`0` when MoE or no FFN).
    pub n_ff: Vec<usize>,
    /// Per-layer expert FFN width (`0` when dense or no FFN).
    pub n_ff_exp: Vec<usize>,
    pub n_expert: usize,
    /// Per-layer active experts (`top_k`).
    pub n_expert_used: Vec<usize>,
    pub n_expert_shared: usize,
    pub moe_latent_size: usize,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub router_bias_on_logits: bool,
    // Attention indexer (DSA)
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    // Householder-3 Gated DeltaNet (GDP)
    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_dt_rank: usize,
    pub ssm_n_group: usize,
    pub ssm_decay_min: f32,
    pub ssm_householder_count: usize,
    // Hyper-connections & norms
    pub hc_mult: usize,
    pub f_norm_rms_eps: f32,
    pub f_norm_eps: f32,
    pub relu_clamp: f32,
    // Tokenizer hints
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub add_bos_token: bool,
}

fn read_u_arr(g: &GgufFile, key: &str, n_layer: usize, default: Option<usize>) -> Result<Vec<usize>, ModelError> {
    if let Some(arr) = g.meta_i64_array(key) {
        if arr.len() < n_layer {
            return Err(ModelError::Unsupported(format!(
                "{key}: array len {} < n_layer {n_layer}",
                arr.len()
            )));
        }
        return Ok(arr[..n_layer].iter().map(|&v| v as usize).collect());
    }
    if let Some(v) = g.meta_u64(key) {
        return Ok(vec![v as usize; n_layer]);
    }
    if let Some(d) = default {
        return Ok(vec![d; n_layer]);
    }
    Err(ModelError::MissingKey(key.into()))
}

impl NemoChonkHparams {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        let arch = g
            .meta_str("general.architecture")
            .ok_or_else(|| ModelError::MissingKey("general.architecture".into()))?;
        if arch != ARCH {
            return Err(ModelError::Unsupported(format!("architecture '{arch}' is not {ARCH}")));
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
        let n_layer_nextn = g.meta_u64(&key("nextn_predict_layers")).unwrap_or(0) as usize;
        let n_head = req_u("attention.head_count")?;
        let head_dim = req_u("attention.key_length")?;
        let v_dim = req_u("attention.value_length").unwrap_or(head_dim);
        if v_dim != head_dim {
            return Err(ModelError::Unsupported("key_length != value_length".into()));
        }
        let n_head_kv = read_u_arr(g, &key("attention.head_count_kv"), n_layer, None)?;
        let n_ff = read_u_arr(g, &key("feed_forward_length"), n_layer, Some(0))?;
        let n_ff_exp = read_u_arr(g, &key("expert_feed_forward_length"), n_layer, Some(0))?;
        let n_expert = req_u("expert_count")?;
        let n_expert_used = read_u_arr(g, &key("expert_used_count"), n_layer, None)?;
        let n_expert_shared = req_u("expert_shared_count")?;
        let moe_latent_size = req_u("moe_latent_size")?;
        let expert_weights_scale = req_f("expert_weights_scale")?;
        let expert_weights_norm = g
            .meta_bool(&key("expert_weights_norm"))
            .ok_or_else(|| ModelError::MissingKey(key("expert_weights_norm")))?;
        let gating_ok = g.meta_u64(&key("expert_gating_func")) == Some(2)
            || g.meta_str(&key("expert_gating_func")) == Some("sigmoid");
        if !gating_ok {
            return Err(ModelError::Unsupported("expected sigmoid expert_gating_func".into()));
        }
        let bias_space = g
            .meta_str(&key("router_bias_space"))
            .ok_or_else(|| ModelError::MissingKey(key("router_bias_space")))?;
        let router_bias_on_logits = match bias_space {
            "score" => false,
            "logit" => true,
            other => return Err(ModelError::Unsupported(format!("router_bias_space '{other}'"))),
        };

        let indexer_n_head = req_u("attention.indexer.head_count")?;
        let indexer_head_size = req_u("attention.indexer.key_length")?;
        let indexer_top_k = req_u("attention.indexer.top_k")?;

        let ssm_d_conv = req_u("ssm.conv_kernel")?;
        let ssm_d_inner = req_u("ssm.inner_size")?;
        let ssm_d_state = req_u("ssm.state_size")?;
        let ssm_dt_rank = req_u("ssm.time_step_rank")?;
        let ssm_n_group = req_u("ssm.group_count")?;
        let ssm_decay_min = g.meta_f32(&key("ssm.decay_min")).unwrap_or(0.0);
        let hc_mult = req_u("hyper_connection.count")?;

        let f_norm_rms_eps = req_f("attention.layer_norm_rms_epsilon")?;
        let f_norm_eps = req_f("attention.layer_norm_epsilon")?;

        if ssm_d_conv != 4
            || hc_mult != HC_STREAMS
            || ssm_dt_rank != ssm_n_group
            || ssm_n_group == 0
            || ssm_d_inner % ssm_n_group != 0
            || n_expert_shared != 1
            || indexer_top_k == 0
        {
            return Err(ModelError::Unsupported("unsupported NemoChonk configuration".into()));
        }
        for il in 0..n_layer {
            if n_head_kv[il] != 0 && n_head_kv[il] != 1 {
                return Err(ModelError::Unsupported(format!(
                    "layer {il}: expected n_head_kv 0 or 1, got {}",
                    n_head_kv[il]
                )));
            }
        }

        let emb = g
            .tensor("token_embd.weight")
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?;
        let n_vocab = emb.dims.get(1).copied().unwrap_or(0) as usize;
        let n_ctx_train = g.meta_u64(&key("context_length")).unwrap_or(32768) as usize;

        Ok(NemoChonkHparams {
            n_vocab,
            n_ctx_train,
            n_embd,
            n_layer,
            n_layer_nextn,
            n_head,
            head_dim,
            n_head_kv,
            n_ff,
            n_ff_exp,
            n_expert,
            n_expert_used,
            n_expert_shared,
            moe_latent_size,
            expert_weights_scale,
            expert_weights_norm,
            router_bias_on_logits,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            ssm_d_conv,
            ssm_d_inner,
            ssm_d_state,
            ssm_dt_rank,
            ssm_n_group,
            ssm_decay_min,
            ssm_householder_count: HOUSEHOLDER_COUNT,
            hc_mult,
            f_norm_rms_eps,
            f_norm_eps,
            relu_clamp: RELU_CLAMP,
            bos_token_id: g.meta_u64("tokenizer.ggml.bos_token_id").map(|v| v as u32),
            eos_token_id: g.meta_u64("tokenizer.ggml.eos_token_id").map(|v| v as u32),
            add_bos_token: g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(true),
        })
    }

    pub fn is_recr(&self, il: usize) -> bool {
        self.n_head_kv[il] == 0
    }

    pub fn is_moe(&self, il: usize) -> bool {
        self.n_ff_exp[il] > 0
    }

    pub fn has_ffn(&self, il: usize) -> bool {
        self.n_ff[il] > 0 || self.n_ff_exp[il] > 0
    }

    pub fn ssm_v_head(&self) -> usize {
        self.ssm_d_inner / self.ssm_n_group
    }

    pub fn ssm_conv_channels(&self) -> usize {
        let h = self.ssm_n_group;
        let d = self.ssm_d_state;
        let v = self.ssm_v_head();
        let r = self.ssm_householder_count;
        h * (d + r * (d + v))
    }
}
