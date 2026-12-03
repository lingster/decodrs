//! The mixture-of-experts FFN (upstream `build_moe_ffn` with sigmoid gating,
//! selection bias, normalised and scaled weights, the `situ` activation and
//! a fused gate/up projection).
//!
//! ```text
//! p        = sigmoid(gate_inp(x))                         [n_expert], f32
//! sel      = top_k(p + exp_probs_b)                       k = n_expert_used
//! w_e      = p_e / (sum_{sel} p + 1e-20) * expert_weights_scale
//! gu       = gate_up_e(x) * gate_up_scale[e]               [2 n_ff]: gate = gu[..n_ff], up = gu[n_ff..]
//! a        = situ(gate, up)
//! out      = sum_{e in sel, in top-k order} w_e * down_e(a) * down_scale[e]
//! ```

use std::collections::BTreeMap;

use super::hparams::InklingHparams;
use super::kernels::situ;
use super::weights::LayerWeights;
use super::Tracer;
use crate::ops::sigmoid;

/// eps added to the sum of the selected weights (`expert_weights_norm_eps`).
const NORM_EPS: f32 = 1e-20;

/// Routing of one token: `(expert, weight)` in top-k order.
pub fn route(hp: &InklingHparams, lw: &LayerWeights, logits: &[f32]) -> Vec<(usize, f32)> {
    let probs: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let sel_score: Vec<f32> = match &lw.exp_probs_b {
        Some(b) => probs.iter().zip(b).map(|(&p, &b)| p + b).collect(),
        None => probs.clone(),
    };
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    // descending score; ties to the lower expert id
    idx.sort_by(|&a, &b| sel_score[b].total_cmp(&sel_score[a]).then(a.cmp(&b)));
    idx.truncate(hp.n_expert_used);
    let sum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>() + NORM_EPS;
    let ws = if hp.expert_weights_scale != 0.0 { hp.expert_weights_scale } else { 1.0 };
    idx.iter().map(|&e| (e, probs[e] / sum * ws)).collect()
}

/// The FFN for `T` normed inputs `x` (`[T][n_embd]`), result `[T][n_embd]`.
/// Tokens routed to the same expert are evaluated together.
pub fn moe(hp: &InklingHparams, lw: &LayerWeights, x: &[f32], tr: &mut Tracer<'_>) -> Vec<f32> {
    let ne = hp.n_embd;
    let nff = hp.n_ff_exp;
    let k = hp.n_expert_used;
    let n_tok = x.len() / ne;
    let logits = lw.gate_inp.matmul(x, n_tok);
    let routes: Vec<Vec<(usize, f32)>> = logits.chunks_exact(hp.n_expert).map(|l| route(hp, lw, l)).collect();
    tr.emit("ffn_moe_logits", &logits);
    tr.emit("ffn_moe_topk", &routes.iter().flatten().map(|&(e, _)| e as f32).collect::<Vec<_>>());
    tr.emit("ffn_moe_weights_scaled", &routes.iter().flatten().map(|&(_, w)| w).collect::<Vec<_>>());
    // per (token, slot) activations and unweighted outputs, for tracing only
    let mut situ_t = if tr.on() { vec![0.0f32; n_tok * k * nff] } else { Vec::new() };
    let mut down_t = if tr.on() { vec![0.0f32; n_tok * k * ne] } else { Vec::new() };

    // expert -> [(token, slot in its top k)]
    let mut by_expert: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (t, r) in routes.iter().enumerate() {
        for (slot, &(e, _)) in r.iter().enumerate() {
            by_expert.entry(e).or_default().push((t, slot));
        }
    }
    // weighted expert outputs [T][k][n_embd], summed in top-k order below
    let mut parts = vec![0.0f32; n_tok * k * ne];
    for (&e, users) in &by_expert {
        let xs: Vec<f32> = users.iter().flat_map(|&(t, _)| x[t * ne..(t + 1) * ne].iter().copied()).collect();
        let gu = lw.gate_up.expert(e, lw.gate_up_scale[e]).matmul(&xs, users.len());
        let act: Vec<f32> = gu
            .chunks_exact(2 * nff)
            .flat_map(|row| (0..nff).map(move |i| (row[i], row[nff + i])))
            .map(|(g, u)| situ(g, u, hp.situ_beta, hp.situ_linear_beta))
            .collect();
        let down = lw.down.expert(e, lw.down_scale[e]).matmul(&act, users.len());
        for (i, &(t, slot)) in users.iter().enumerate() {
            if tr.on() {
                situ_t[(t * k + slot) * nff..][..nff].copy_from_slice(&act[i * nff..(i + 1) * nff]);
                down_t[(t * k + slot) * ne..][..ne].copy_from_slice(&down[i * ne..(i + 1) * ne]);
            }
            let w = routes[t][slot].1;
            let dst = &mut parts[(t * k + slot) * ne..][..ne];
            for (d, &v) in dst.iter_mut().zip(&down[i * ne..(i + 1) * ne]) {
                *d = v * w;
            }
        }
    }
    tr.emit("ffn_moe_situ", &situ_t);
    tr.emit("ffn_moe_down", &down_t);
    let mut out = vec![0.0f32; n_tok * ne];
    for t in 0..n_tok {
        let o = &mut out[t * ne..(t + 1) * ne];
        for slot in 0..k {
            for (d, &v) in o.iter_mut().zip(&parts[(t * k + slot) * ne..][..ne]) {
                *d += v;
            }
        }
    }
    out
}
