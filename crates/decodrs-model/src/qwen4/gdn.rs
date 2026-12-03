//! Gated delta net block (upstream `build_layer_attn_linear`): the `qwen35`
//! recurrence with two differences, an L2 norm with eps inside the root and
//! a sigmoid (not silu) output gate.
//!
//! ```text
//! [q|k|v] = silu(causal_conv4(attn_qkv(x)))      q,k: 16 heads, v: 48 heads, 128 each
//! q, k    = q / sqrt(|q|^2 + eps), same for k
//! beta    = sigmoid(ssm_beta(x));  g = ssm_a * softplus(ssm_alpha(x) + dt_bias)
//! per value head h (key head h % 16):
//!   S = exp(g) S;  S += beta (v - S k) k^T;  o = S q / sqrt(128)
//! out     = ssm_out(rms_norm(o) * ssm_norm * sigmoid(attn_gate(x)))
//! ```

use rayon::prelude::*;

use crate::ops::{dot, rms_norm, sigmoid, silu, softplus};

use super::hparams::Qwen4Hparams;
use super::norm::l2_norm_inplace;
use super::state::GdnState;
use super::weights::GdnWeights;

pub fn gdn_block(hp: &Qwen4Hparams, w: &GdnWeights, x: &[f32], n_tok: usize, st: &mut GdnState) -> Vec<f32> {
    let (d, nk, nv) = (hp.gdn_head_dim(), hp.gdn_k_heads(), hp.gdn_v_heads());
    let (key_dim, c, kc) = (hp.gdn_key_dim(), hp.gdn_conv_dim(), hp.ssm_d_conv);
    let km1 = kc - 1;
    let qkv = w.qkv.matmul(x, n_tok);
    let z = w.gate.matmul(x, n_tok);
    let beta = w.beta.matmul(x, n_tok);
    let alpha = w.alpha.matmul(x, n_tok);

    // causal depthwise conv over [stored | this chunk], then silu
    let conv_state = &st.conv;
    let window = |ch: usize, i: usize| if i < km1 { conv_state[ch * km1 + i] } else { qkv[(i - km1) * c + ch] };
    let mut y = vec![0.0f32; n_tok * c];
    y.par_chunks_mut(c).enumerate().for_each(|(t, y)| {
        for (ch, y) in y.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for i in 0..kc {
                sum += window(ch, t + i) * w.conv[ch * kc + i];
            }
            *y = silu(sum);
        }
    });
    let new_conv: Vec<f32> = (0..c).flat_map(|ch| (0..km1).map(move |i| (ch, i))).map(|(ch, i)| window(ch, n_tok + i)).collect();
    st.conv = new_conv;

    let mut q = Vec::with_capacity(n_tok * key_dim);
    let mut k = Vec::with_capacity(n_tok * key_dim);
    let mut v = Vec::with_capacity(n_tok * nv * d);
    for row in y.chunks_exact(c) {
        q.extend_from_slice(&row[..key_dim]);
        k.extend_from_slice(&row[key_dim..2 * key_dim]);
        v.extend_from_slice(&row[2 * key_dim..]);
    }
    l2_norm_inplace(&mut q, d, hp.eps);
    l2_norm_inplace(&mut k, d, hp.eps);

    let scale = 1.0 / (d as f32).sqrt();
    let per_head: Vec<Vec<f32>> = st
        .s
        .par_chunks_mut(d * d)
        .enumerate()
        .map(|(hv, m)| {
            let hk = hv % nk;
            let mut out = vec![0.0f32; n_tok * d];
            let mut delta = vec![0.0f32; d];
            for t in 0..n_tok {
                let b = sigmoid(beta[t * nv + hv]);
                let g = w.a[hv] * softplus(alpha[t * nv + hv] + w.dt_bias[hv]);
                let (kt, qt, vt) = (&k[(t * nk + hk) * d..][..d], &q[(t * nk + hk) * d..][..d], &v[(t * nv + hv) * d..][..d]);
                let decay = g.exp();
                m.iter_mut().for_each(|x| *x *= decay);
                for j in 0..d {
                    delta[j] = (vt[j] - dot(&m[j * d..(j + 1) * d], kt)) * b;
                }
                for j in 0..d {
                    let dj = delta[j];
                    m[j * d..(j + 1) * d].iter_mut().zip(kt).for_each(|(m, &k)| *m += dj * k);
                }
                for j in 0..d {
                    out[t * d + j] = dot(&m[j * d..(j + 1) * d], qt) * scale;
                }
            }
            out
        })
        .collect();
    let mut o = vec![0.0f32; n_tok * nv * d];
    for (hv, out) in per_head.iter().enumerate() {
        for t in 0..n_tok {
            o[(t * nv + hv) * d..][..d].copy_from_slice(&out[t * d..(t + 1) * d]);
        }
    }
    let mut o = rms_norm(&o, &w.norm, hp.eps);
    o.iter_mut().zip(&z).for_each(|(o, &z)| *o *= sigmoid(z));
    w.out.matmul(&o, n_tok)
}
