//! The attention block of one layer visit (upstream `build_layer`,
//! "self-attention"): projections, short convolutions on K and V, clips,
//! relative-position bias with a per-query sink, the sigmoid output gate,
//! the output projection and its short convolution.

use rayon::prelude::*;

use super::conv::{convolve, Dynamic};
use super::hparams::InklingHparams;
use super::kernels::{clip_inplace, rms_norm_plain_inplace};
use super::state::{ConvOffsets, SlotState};
use super::weights::LayerWeights;
use super::{Numerics, Tracer};
use crate::ops::{dot, round_f16_inplace, sigmoid};

/// Run the attention block for `T` tokens at positions `pos0..pos0 + T`.
/// `inputs` are the normed q, k and v inputs (`[T][n_embd]` each). Appends
/// to the slot's key/value cache and advances its conv history. Returns the
/// block output `[T][n_embd]` (after `attn_output` and its convolution).
pub fn attention(
    hp: &InklingHparams,
    lw: &LayerWeights,
    slot_state: &mut SlotState,
    inputs: [&[f32]; 3],
    pos0: usize,
    numerics: Numerics,
    tr: &mut Tracer<'_>,
) -> Vec<f32> {
    let n_tok = inputs[0].len() / hp.n_embd;
    let (hd, nh, nkv, nrel, nconv) = (hp.head_dim, hp.n_head, hp.n_head_kv, hp.n_relative, hp.n_conv);
    let kvw = hp.n_embd_kv();
    let off = ConvOffsets::new(hp);

    let mut q = lw.wq.matmul(inputs[0], n_tok);
    let k_raw = lw.wk.matmul(inputs[1], n_tok);
    let v_raw = lw.wv.matmul(inputs[2], n_tok);
    let k_dyn = lw.k_conv_proj.as_ref().map(|m| m.matmul(inputs[1], n_tok));
    let v_dyn = lw.v_conv_proj.as_ref().map(|m| m.matmul(inputs[2], n_tok));
    fn dynamic(taps: &Option<Vec<f32>>, n_heads: usize) -> Option<Dynamic<'_>> {
        taps.as_ref().map(|t| Dynamic { taps: t, n_heads })
    }
    let mut k = convolve(&k_raw, kvw, &lw.k_conv, nconv, dynamic(&k_dyn, nkv), slot_state.hist(off.k, kvw, nconv));
    let mut v = convolve(&v_raw, kvw, &lw.v_conv, nconv, dynamic(&v_dyn, nkv), slot_state.hist(off.v, kvw, nconv));
    let mut r = lw.wrel.matmul(inputs[0], n_tok);

    clip_inplace(&mut q, hd, Some(&lw.q_clip), hp.f_qk_clip);
    clip_inplace(&mut k, hd, None, hp.f_qk_clip);
    rms_norm_plain_inplace(&mut v, hd, hp.f_norm_rms_eps);
    clip_inplace(&mut r, nrel, Some(&lw.rel_clip), hp.f_relative_clip);
    if !lw.swa {
        for t in 0..n_tok {
            let tau = hp.tau(pos0 + t);
            q[t * nh * hd..(t + 1) * nh * hd].iter_mut().for_each(|x| *x *= tau);
            r[t * nh * nrel..(t + 1) * nh * nrel].iter_mut().for_each(|x| *x *= tau);
        }
    }
    tr.emit("Qcur", &q);
    tr.emit("Kcur", &k);
    tr.emit("Vcur", &v);
    tr.emit("Rcur", &r);
    let sinks = lw.sink_proj.matmul(inputs[0], n_tok);

    if numerics == Numerics::GgmlCpu {
        // f16 cache; ggml's CPU flash attention also converts q to f16
        round_f16_inplace(&mut k);
        round_f16_inplace(&mut v);
        round_f16_inplace(&mut q);
    } else if numerics == Numerics::F16Cache {
        round_f16_inplace(&mut k);
        round_f16_inplace(&mut v);
    }
    slot_state.k.extend_from_slice(&k);
    slot_state.v.extend_from_slice(&v);
    let o = attend(hp, lw, slot_state, &q, &r, &sinks, pos0, n_tok);
    tr.emit("kqv_out", &o);

    let gate = lw.wgate.matmul(inputs[0], n_tok);
    let gated: Vec<f32> = o.iter().zip(&gate).map(|(&x, &g)| x * sigmoid(g)).collect();
    let proj = lw.wo.matmul(&gated, n_tok);
    let ne = hp.n_embd;
    let out = convolve(&proj, ne, &lw.attn_post_conv, nconv, None, slot_state.hist(off.attn, ne, nconv));
    tr.emit("attn_out", &out);
    out
}

/// Softmax attention of every (token, head) over the slot's visible keys:
///
/// ```text
/// bias(d) = <r[t][h], rel_bias[d]> - sink[t][h]   for d < extent,   -sink[t][h] beyond
/// s_j     = <q[t][h], k_j[h / 3]> / sqrt(head_dim) + bias(p - pos_j)
/// o[t][h] = sum_j exp(s_j) v_j / (1 + sum_j exp(s_j))     (the sink is a zero logit)
/// ```
///
/// Visible: `pos_j <= p`, and on sliding layers `p - pos_j < n_swa`.
#[allow(clippy::too_many_arguments)]
fn attend(
    hp: &InklingHparams,
    lw: &LayerWeights,
    st: &SlotState,
    q: &[f32],
    r: &[f32],
    sinks: &[f32],
    pos0: usize,
    n_tok: usize,
) -> Vec<f32> {
    let (hd, nh, nrel) = (hp.head_dim, hp.n_head, hp.n_relative);
    let kvw = hp.n_embd_kv();
    let group = nh / hp.n_head_kv;
    let extent = lw.rel_bias.len() / nrel;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut o = vec![0.0f32; n_tok * nh * hd];
    o.par_chunks_mut(hd).enumerate().for_each(|(th, out)| {
        let (t, h) = (th / nh, th % nh);
        let p = pos0 + t;
        let lo = if lw.swa { (p + 1).saturating_sub(hp.n_swa) } else { 0 };
        assert!(lo >= st.first, "attention: position {lo} was dropped from the cache");
        let qh = &q[th * hd..(th + 1) * hd];
        let rh = &r[th * nrel..(th + 1) * nrel];
        let sink = sinks[t * nh + h];
        let kvh = (h / group) * hd;
        let mut s: Vec<f32> = (lo..=p)
            .map(|j| {
                let row = (j - st.first) * kvw + kvh;
                let d = p - j;
                let rb = if d < extent { dot(rh, &lw.rel_bias[d * nrel..(d + 1) * nrel]) } else { 0.0 };
                dot(qh, &st.k[row..row + hd]) * scale + (rb - sink)
            })
            .collect();
        let m = s.iter().copied().fold(0.0f32, f32::max); // the sink logit 0 takes part
        let mut sum = (-m).exp() as f64;
        for x in s.iter_mut() {
            *x = (*x - m).exp();
            sum += *x as f64;
        }
        let inv = (1.0 / sum) as f32;
        out.fill(0.0);
        for (j, &w) in (lo..=p).zip(&s) {
            let row = (j - st.first) * kvw + kvh;
            for (o, &vv) in out.iter_mut().zip(&st.v[row..row + hd]) {
                *o += w * vv;
            }
        }
        out.iter_mut().for_each(|x| *x *= inv);
    });
    o
}
