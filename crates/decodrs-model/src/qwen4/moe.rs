//! The MoE FFN (upstream `build_layer_ffn`: `build_moe_ffn` with softmax
//! gating and normalised weights, plus a sigmoid-gated shared expert).
//!
//! ```text
//! p     = softmax(ffn_gate_inp(x))                 [n_expert]
//! sel   = top_k(p), k = n_expert_used              ties to the lower id
//! w_e   = p_e / sum_sel p                          (times expert_weights_scale when not 0 or 1)
//! out   = sum_{e in sel} w_e down_e(silu(gate_e(x)) * up_e(x))
//!       + sigmoid(ffn_gate_inp_shexp . x) * down_sh(silu(gate_sh(x)) * up_sh(x))
//! ```

use std::collections::BTreeMap;

use crate::inkling::mat::Mat;
use crate::ops::{dot, sigmoid, silu};

use super::hparams::Qwen4Hparams;
use super::weights::MoeWeights;

/// Routing of one token: `(expert, weight)` in descending probability.
pub fn route(hp: &Qwen4Hparams, logits: &[f32]) -> Vec<(usize, f32)> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
    let inv = 1.0 / e.iter().sum::<f32>();
    let p: Vec<f32> = e.iter().map(|&x| x * inv).collect();
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    idx.truncate(hp.n_expert_used);
    let sum = idx.iter().map(|&i| p[i]).sum::<f32>().max(6.103_515_6e-5);
    let s = if hp.expert_weights_scale != 0.0 { hp.expert_weights_scale } else { 1.0 };
    idx.iter().map(|&i| (i, p[i] / sum * s)).collect()
}

/// `down(silu(gate(x)) * up(x))` for `n` inputs.
fn swiglu(gate: &Mat, up: &Mat, down: &Mat, x: &[f32], n: usize) -> Vec<f32> {
    let mut g = gate.matmul(x, n);
    let u = up.matmul(x, n);
    g.iter_mut().zip(&u).for_each(|(g, &u)| *g = silu(*g) * u);
    down.matmul(&g, n)
}

/// The FFN for `T` inputs `x` (`[T][n_embd]`); tokens routed to the same
/// expert are evaluated together.
pub fn moe(hp: &Qwen4Hparams, w: &MoeWeights, x: &[f32], n_tok: usize) -> Vec<f32> {
    let ne = hp.n_embd;
    let k = hp.n_expert_used;
    let logits = w.gate_inp.matmul(x, n_tok);
    let routes: Vec<Vec<(usize, f32)>> = logits.chunks_exact(hp.n_expert).map(|l| route(hp, l)).collect();
    let mut by_expert: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (t, r) in routes.iter().enumerate() {
        for (slot, &(e, _)) in r.iter().enumerate() {
            by_expert.entry(e).or_default().push((t, slot));
        }
    }
    // weighted expert outputs [T][k][n_embd], summed in top-k order
    let mut parts = vec![0.0f32; n_tok * k * ne];
    for (&e, users) in &by_expert {
        let xs: Vec<f32> = users.iter().flat_map(|&(t, _)| x[t * ne..(t + 1) * ne].iter().copied()).collect();
        let sg = w.gate_scale.as_ref().map_or(1.0, |s| s[e]);
        let su = w.up_scale.as_ref().map_or(1.0, |s| s[e]);
        let sd = w.down_scale.as_ref().map_or(1.0, |s| s[e]);
        let y = swiglu(&w.gate.expert(e, sg), &w.up.expert(e, su), &w.down.expert(e, sd), &xs, users.len());
        for (i, &(t, slot)) in users.iter().enumerate() {
            let wt = routes[t][slot].1;
            parts[(t * k + slot) * ne..][..ne].iter_mut().zip(&y[i * ne..][..ne]).for_each(|(d, &v)| *d = v * wt);
        }
    }
    let sh = swiglu(&w.gate_sh, &w.up_sh, &w.down_sh, x, n_tok);
    let mut out = vec![0.0f32; n_tok * ne];
    for (t, o) in out.chunks_exact_mut(ne).enumerate() {
        for slot in 0..k {
            o.iter_mut().zip(&parts[(t * k + slot) * ne..][..ne]).for_each(|(d, &v)| *d += v);
        }
        let g = sigmoid(dot(&w.gate_inp_sh, &x[t * ne..][..ne]));
        o.iter_mut().zip(&sh[t * ne..][..ne]).for_each(|(d, &v)| *d += v * g);
    }
    out
}
