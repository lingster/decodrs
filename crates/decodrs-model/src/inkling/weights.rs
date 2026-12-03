//! The tensors of an `inkling2_loop` GGUF, checked against the shapes
//! upstream's `load_arch_tensors` asks for. Large matrices stay packed
//! ([`Mat`]); norms, conv taps, clip scales, bias tables and queries are
//! read into `Vec<f32>`.

use std::sync::Arc;

use decodrs_gguf::GgufFile;

use super::hparams::InklingHparams;
use super::mat::{load_vec, load_vec_opt, Mat};
use crate::hparams::ModelError;

/// Q, K, V, FFN: the four inputs a loop controller can blend a message into.
pub const N_CTRL: usize = 4;
pub const CTRL_FFN: usize = 3;

/// Input norms of the attention block.
pub enum AttnNorm {
    /// Sliding layers: one norm for q, k and v.
    Shared(Vec<f32>),
    /// Full-attention layers: separate q, k and v norms.
    Separate([Vec<f32>; 3]),
}

pub struct LayerWeights {
    pub swa: bool,
    pub attn_norm: AttnNorm,
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    /// Output gate, from the q input: `sigmoid(attn_gate(x))` per channel.
    pub wgate: Mat,
    /// Relative-position query `[n_head][n_relative]`.
    pub wrel: Mat,
    /// One sink logit per head.
    pub sink_proj: Mat,
    /// Dynamic conv taps for K and V `[n_head_kv][n_conv]` (full-attention layers only).
    pub k_conv_proj: Option<Mat>,
    pub v_conv_proj: Option<Mat>,
    /// `[n_head][head_dim]` per-channel scale before the q clip.
    pub q_clip: Vec<f32>,
    /// `[n_head][n_relative]` per-channel scale before the r clip.
    pub rel_clip: Vec<f32>,
    /// `[extent][n_relative]`: column `d` is the bias direction of distance `d`.
    pub rel_bias: Vec<f32>,
    /// Static conv taps `[channels][n_conv]`, tap `n_conv - 1` = current token.
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub attn_post_conv: Vec<f32>,
    pub ffn_post_conv: Vec<f32>,
    /// Depth-attention queries `[n_q][n_embd]` (1 on sliding, 3 on full layers; absent on layer 0).
    pub attn_res_query: Option<Vec<f32>>,
    pub ffn_res_query: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    /// Router `[n_expert][n_embd]` (F32).
    pub gate_inp: Mat,
    pub exp_probs_b: Option<Vec<f32>>,
    /// Experts: `gate_up` `[n_expert][2 n_ff][n_embd]` (gate rows first), `down` `[n_expert][n_embd][n_ff]`.
    pub gate_up: Mat,
    pub gate_up_scale: Vec<f32>,
    pub down: Mat,
    pub down_scale: Vec<f32>,
}

/// One loop controller: `[norm(x); norm(msg)]` -> rank -> gain, forget.
pub struct Ctrl {
    pub down: Mat,
    pub gain: Mat,
    pub forget: Mat,
}

/// Weights only the looped passes (> 0) of a core layer use.
pub struct LoopWeights {
    /// Message queries `[N_CTRL][n_embd]` (q, k, v, ffn).
    pub msg_query: Vec<f32>,
    pub ctrl: [Ctrl; N_CTRL],
}

pub struct Weights {
    pub tok_embd: Mat,
    pub tok_norm: Vec<f32>,
    pub output: Mat,
    pub output_norm: Vec<f32>,
    pub output_res_query: Vec<f32>,
    pub layers: Vec<LayerWeights>,
    /// Indexed by `il - loop_start`.
    pub loops: Vec<LoopWeights>,
}

impl Weights {
    /// `emulate`: round activations like ggml's CPU backend ([`super::Numerics::GgmlCpu`]).
    pub fn load(g: &Arc<GgufFile>, hp: &InklingHparams, emulate: bool) -> Result<Self, ModelError> {
        let ne = hp.n_embd;
        Ok(Weights {
            tok_embd: Mat::load(g, "token_embd.weight", ne, hp.n_vocab_padded)?,
            tok_norm: load_vec(g, "token_embd_norm.weight", ne)?,
            output: Mat::load(g, "output.weight", ne, hp.n_vocab_padded)?.emulating(emulate),
            output_norm: load_vec(g, "output_norm.weight", ne)?,
            output_res_query: load_vec(g, "output_res_query.weight", ne)?,
            layers: (0..hp.n_layer).map(|il| load_layer(g, hp, il, emulate)).collect::<Result<_, _>>()?,
            loops: (hp.loop_start..hp.loop_end).map(|il| load_loop(g, hp, il)).collect::<Result<_, _>>()?,
        })
    }
}

fn load_layer(g: &Arc<GgufFile>, hp: &InklingHparams, il: usize, emu: bool) -> Result<LayerWeights, ModelError> {
    let n = |s: &str| format!("blk.{il}.{s}");
    let (ne, hd, nh, nkv) = (hp.n_embd, hp.head_dim, hp.n_head, hp.n_head_kv);
    let (nrel, nconv, nexp, nff) = (hp.n_relative, hp.n_conv, hp.n_expert, hp.n_ff_exp);
    let swa = hp.is_swa(il);
    let mat = |s: &str, n_in, n_out| Mat::load(g, &n(s), n_in, n_out).map(|m| m.emulating(emu));
    let vec = |s: &str, len| load_vec(g, &n(s), len);
    let (attn_norm, k_conv_proj, v_conv_proj) = if swa {
        (AttnNorm::Shared(vec("attn_norm.weight", ne)?), None, None)
    } else {
        (
            AttnNorm::Separate([
                vec("attn_q_inp_norm.weight", ne)?,
                vec("attn_k_inp_norm.weight", ne)?,
                vec("attn_v_inp_norm.weight", ne)?,
            ]),
            Some(mat("attn_k_conv_proj.weight", ne, nconv * nkv)?),
            Some(mat("attn_v_conv_proj.weight", ne, nconv * nkv)?),
        )
    };
    let n_q = if swa { 1 } else { 3 };
    let expert_scale = |s: &str| -> Result<Vec<f32>, ModelError> {
        Ok(load_vec_opt(g, &n(s), nexp)?.unwrap_or_else(|| vec![1.0; nexp]))
    };
    Ok(LayerWeights {
        swa,
        attn_norm,
        wq: mat("attn_q.weight", ne, hd * nh)?,
        wk: mat("attn_k.weight", ne, hd * nkv)?,
        wv: mat("attn_v.weight", ne, hd * nkv)?,
        wo: mat("attn_output.weight", hd * nh, ne)?,
        wgate: mat("attn_gate.weight", ne, hd * nh)?,
        wrel: mat("attn_rel.weight", ne, nrel * nh)?,
        sink_proj: mat("attn_sink_proj.weight", ne, nh)?,
        k_conv_proj,
        v_conv_proj,
        q_clip: vec("attn_q_clip.weight", hd * nh)?,
        rel_clip: vec("attn_rel_clip.weight", nrel * nh)?,
        rel_bias: vec("attn_rel_bias.weight", nrel * hp.extent(il))?,
        k_conv: vec("attn_k_conv.weight", nconv * hd * nkv)?,
        v_conv: vec("attn_v_conv.weight", nconv * hd * nkv)?,
        attn_post_conv: vec("attn_post_conv.weight", nconv * ne)?,
        ffn_post_conv: vec("ffn_post_conv.weight", nconv * ne)?,
        attn_res_query: if il > 0 { Some(vec("attn_res_query.weight", n_q * ne)?) } else { None },
        ffn_res_query: vec("ffn_res_query.weight", ne)?,
        ffn_norm: vec("ffn_norm.weight", ne)?,
        gate_inp: mat("ffn_gate_inp.weight", ne, nexp)?,
        exp_probs_b: load_vec_opt(g, &n("exp_probs_b.bias"), nexp)?,
        gate_up: Mat::load_experts(g, &n("ffn_gate_up_exps.weight"), ne, 2 * nff, nexp)?.emulating(emu),
        gate_up_scale: expert_scale("ffn_gate_up_exps.scale")?,
        down: Mat::load_experts(g, &n("ffn_down_exps.weight"), nff, ne, nexp)?.emulating(emu),
        down_scale: expert_scale("ffn_down_exps.scale")?,
    })
}

fn load_loop(g: &Arc<GgufFile>, hp: &InklingHparams, il: usize) -> Result<LoopWeights, ModelError> {
    let (ne, r) = (hp.n_embd, hp.gate_rank);
    let ctrl = |c: &str| -> Result<Ctrl, ModelError> {
        Ok(Ctrl {
            down: Mat::load(g, &format!("blk.{il}.loop_{c}_ctrl_down.weight"), 2 * ne, r)?,
            gain: Mat::load(g, &format!("blk.{il}.loop_{c}_ctrl_gain.weight"), r, ne)?,
            forget: Mat::load(g, &format!("blk.{il}.loop_{c}_ctrl_forget.weight"), r, ne)?,
        })
    };
    Ok(LoopWeights {
        msg_query: load_vec(g, &format!("blk.{il}.loop_msg_query.weight"), N_CTRL * ne)?,
        ctrl: [ctrl("q")?, ctrl("k")?, ctrl("v")?, ctrl("ffn")?],
    })
}
