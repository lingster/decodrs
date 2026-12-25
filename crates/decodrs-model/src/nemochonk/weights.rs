//! Weight loader for `nemochonk` GGUF files (trunk layers `0..n_layer`).

use std::sync::Arc;

use decodrs_gguf::{ggml_type, quant, GgufFile};

use super::hparams::NemoChonkHparams;
use crate::hparams::ModelError;
use crate::inkling::mat::Mat;

fn load_vec(g: &GgufFile, name: &str, expected: usize) -> Result<Vec<f32>, ModelError> {
    let t = g
        .tensor(name)
        .ok_or_else(|| ModelError::MissingTensor(name.into()))?;
    let n: usize = t.dims.iter().map(|&d| d as usize).product();
    if n != expected {
        return Err(ModelError::Unsupported(format!(
            "{name}: {n} elements (dims {:?}), expected {expected}",
            t.dims
        )));
    }
    let raw = g.tensor_bytes(t);
    match t.ggml_type {
        ggml_type::F32 => Ok(raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()),
        ggml_type::F16 => Ok(raw
            .chunks_exact(2)
            .map(|b| quant::f16_to_f32(u16::from_le_bytes(b.try_into().unwrap())))
            .collect()),
        ggml_type::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|b| quant::bf16_to_f32(u16::from_le_bytes(b.try_into().unwrap())))
            .collect()),
        other => Err(ModelError::Unsupported(format!(
            "{name}: unsupported 1D/small tensor type {other}"
        ))),
    }
}

pub struct GdpWeights {
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    pub wg: Mat,
    /// `[channels, d_conv]` (GGUF dims `[d_conv, channels]`)
    pub ssm_conv1d: Vec<f32>,
    pub ssm_alpha: Mat,
    pub ssm_beta: Mat,
    pub ssm_a: Vec<f32>,
    pub ssm_dt_b: Vec<f32>,
    pub ssm_norm: Vec<f32>,
}

pub struct MqaWeights {
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    pub indexer_q_norm: Vec<f32>,
    pub indexer_q_norm_b: Vec<f32>,
    pub indexer_k_norm: Vec<f32>,
    pub indexer_k_norm_b: Vec<f32>,
    pub indexer_attn_q_b: Mat,
    pub indexer_attn_k: Mat,
    pub indexer_proj: Mat,
}

pub enum MixerWeights {
    Gdp(GdpWeights),
    Mqa(MqaWeights),
}

pub struct MoeWeights {
    pub hc_moe_read: Vec<f32>,
    pub ffn_pre_exp_norm: Vec<f32>,
    pub ffn_gate_inp: Mat,
    pub ffn_exp_probs_b: Vec<f32>,
    pub ffn_latent_down: Mat,
    pub ffn_latent_up: Mat,
    pub ffn_routed_norm: Vec<f32>,
    pub ffn_up_exps: Mat,
    pub ffn_down_exps: Mat,
    pub ffn_up_shexp: Mat,
    pub ffn_down_shexp: Mat,
}

pub struct DenseFfnWeights {
    pub ffn_up: Mat,
    pub ffn_down: Mat,
}

pub enum FfnWeights {
    None,
    Dense(DenseFfnWeights),
    Moe(MoeWeights),
}

pub struct NemoChonkLayerWeights {
    pub attn_norm: Vec<f32>,
    pub hc_attn_read: Vec<f32>,
    pub hc_attn_write: Vec<f32>,
    /// Row-major `[n_stream, n_stream]` (`mix[out * S + in]`).
    pub hc_attn_mix: Vec<f32>,
    pub mixer: MixerWeights,
    pub ffn_norm: Option<Vec<f32>>,
    pub hc_ffn_read: Option<Vec<f32>>,
    pub hc_ffn_write: Option<Vec<f32>>,
    pub hc_ffn_mix: Option<Vec<f32>>,
    pub ffn: FfnWeights,
}

pub struct NemoChonkWeights {
    pub tok_embd: Mat,
    pub output: Mat,
    pub output_norm: Vec<f32>,
    pub hc_head_read: Vec<f32>,
    pub layers: Vec<NemoChonkLayerWeights>,
}

impl NemoChonkWeights {
    pub fn load(g: &Arc<GgufFile>, hp: &NemoChonkHparams) -> Result<Self, ModelError> {
        let ne = hp.n_embd;
        let ns = hp.hc_mult;
        let tok_embd = Mat::load(g, "token_embd.weight", ne, hp.n_vocab)?;
        let output = Mat::load(g, "output.weight", ne, hp.n_vocab)?;
        let output_norm = load_vec(g, "output_norm.weight", ne)?;
        let hc_head_read = load_vec(g, "hc_head_read.weight", ns)?;

        let mut layers = Vec::with_capacity(hp.n_layer);
        for i in 0..hp.n_layer {
            let tn = |s: &str| format!("blk.{i}.{s}");
            let attn_norm = load_vec(g, &tn("attn_norm.weight"), ne)?;
            let hc_attn_read = load_vec(g, &tn("hc_attn_read.weight"), ns)?;
            let hc_attn_write = load_vec(g, &tn("hc_attn_write.weight"), ns)?;
            let hc_attn_mix = load_vec(g, &tn("hc_attn_mix.weight"), ns * ns)?;

            let mixer = if hp.is_recr(i) {
                let h = hp.ssm_n_group;
                let d = hp.ssm_d_state * h;
                let v = hp.ssm_d_inner;
                let r = hp.ssm_householder_count;
                let k = hp.ssm_d_conv;
                let ch = d + r * (d + v);
                MixerWeights::Gdp(GdpWeights {
                    wq: Mat::load(g, &tn("attn_q.weight"), ne, d)?,
                    wk: Mat::load(g, &tn("attn_k.weight"), ne, d * r)?,
                    wv: Mat::load(g, &tn("attn_v.weight"), ne, v * r)?,
                    wo: Mat::load(g, &tn("attn_output.weight"), v, ne)?,
                    wg: Mat::load(g, &tn("attn_gate.weight"), ne, v)?,
                    ssm_conv1d: load_vec(g, &tn("ssm_conv1d.weight"), k * ch)?,
                    ssm_alpha: Mat::load(g, &tn("ssm_alpha.weight"), ne, h)?,
                    ssm_beta: Mat::load(g, &tn("ssm_beta.weight"), ne, h * r)?,
                    ssm_a: load_vec(g, &tn("ssm_a.weight"), h)
                        .or_else(|_| load_vec(g, &tn("ssm_a"), h))?,
                    ssm_dt_b: load_vec(g, &tn("ssm_dt.bias"), h)?,
                    ssm_norm: load_vec(g, &tn("ssm_norm.weight"), v)?,
                })
            } else {
                let ih = hp.indexer_n_head;
                let id = hp.indexer_head_size;
                let nq = hp.n_head * hp.head_dim;
                let nkv = hp.n_head_kv[i] * hp.head_dim;
                MixerWeights::Mqa(MqaWeights {
                    wq: Mat::load(g, &tn("attn_q.weight"), ne, nq)?,
                    wk: Mat::load(g, &tn("attn_k.weight"), ne, nkv)?,
                    wv: Mat::load(g, &tn("attn_v.weight"), ne, nkv)?,
                    wo: Mat::load(g, &tn("attn_output.weight"), nq, ne)?,
                    indexer_q_norm: load_vec(g, &tn("indexer.q_norm.weight"), ne)?,
                    indexer_q_norm_b: load_vec(g, &tn("indexer.q_norm.bias"), ne)?,
                    indexer_k_norm: load_vec(g, &tn("indexer.k_norm.weight"), id)?,
                    indexer_k_norm_b: load_vec(g, &tn("indexer.k_norm.bias"), id)?,
                    indexer_attn_q_b: Mat::load(g, &tn("indexer.attn_q_b.weight"), ne, id * ih)?,
                    indexer_attn_k: Mat::load(g, &tn("indexer.attn_k.weight"), ne, id)?,
                    indexer_proj: Mat::load(g, &tn("indexer.proj.weight"), ne, ih)?,
                })
            };

            let (ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_mix, ffn) = if !hp.has_ffn(i) {
                (None, None, None, None, FfnWeights::None)
            } else {
                let fn_w = Some(load_vec(g, &tn("ffn_norm.weight"), ne)?);
                let hr = Some(load_vec(g, &tn("hc_ffn_read.weight"), ns)?);
                let hw = Some(load_vec(g, &tn("hc_ffn_write.weight"), ns)?);
                let hm = Some(load_vec(g, &tn("hc_ffn_mix.weight"), ns * ns)?);
                let ffn = if !hp.is_moe(i) {
                    let nf = hp.n_ff[i];
                    FfnWeights::Dense(DenseFfnWeights {
                        ffn_up: Mat::load(g, &tn("ffn_up.weight"), ne, nf)?,
                        ffn_down: Mat::load(g, &tn("ffn_down.weight"), nf, ne)?,
                    })
                } else {
                    let d = hp.moe_latent_size;
                    let f = hp.n_ff_exp[i];
                    let nexp = hp.n_expert;
                    FfnWeights::Moe(MoeWeights {
                        hc_moe_read: load_vec(g, &tn("hc_moe_read.weight"), ns)?,
                        ffn_pre_exp_norm: load_vec(g, &tn("ffn_pre_exp_norm.weight"), ne)?,
                        ffn_gate_inp: Mat::load(g, &tn("ffn_gate_inp.weight"), ne, nexp)?,
                        ffn_exp_probs_b: load_vec(g, &tn("exp_probs_b.bias"), nexp)?,
                        ffn_latent_down: Mat::load(g, &tn("ffn_latent_down.weight"), ne, d)?,
                        ffn_latent_up: Mat::load(g, &tn("ffn_latent_up.weight"), d, ne)?,
                        ffn_routed_norm: load_vec(g, &tn("ffn_routed_norm.weight"), d)?,
                        ffn_up_exps: Mat::load_experts(g, &tn("ffn_up_exps.weight"), d, f, nexp)?,
                        ffn_down_exps: Mat::load_experts(g, &tn("ffn_down_exps.weight"), f, d, nexp)?,
                        ffn_up_shexp: Mat::load(g, &tn("ffn_up_shexp.weight"), ne, f)?,
                        ffn_down_shexp: Mat::load(g, &tn("ffn_down_shexp.weight"), f, ne)?,
                    })
                };
                (fn_w, hr, hw, hm, ffn)
            };

            layers.push(NemoChonkLayerWeights {
                attn_norm,
                hc_attn_read,
                hc_attn_write,
                hc_attn_mix,
                mixer,
                ffn_norm,
                hc_ffn_read,
                hc_ffn_write,
                hc_ffn_mix,
                ffn,
            });
        }

        Ok(NemoChonkWeights {
            tok_embd,
            output,
            output_norm,
            hc_head_read,
            layers,
        })
    }
}
