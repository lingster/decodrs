//! Hyper-connections (upstream `build_hc_mix` / `build_hc_combine`): the
//! residual is `hc` parallel streams of `n_embd`; a mixer collapses them into
//! the block input, a combine adds the block output back to every stream with
//! its own weight.
//!
//! ```text
//! xn_s    = rms_norm(x_s) * gamma_s                      s = 0..hc, per stream
//! lo      = silu(down(xn) / hc)                          [low rank]
//! gate    = up(lo)                                       [hc][n_embd]
//! cur     = (1/hc) sum_s xn_s * sigmoid(gate_s)          [n_embd]   (block input)
//! inject  = inject(xn) / hc                              [hc]
//! x_s    += 2 sigmoid(inject_s) * block_out              (combine)
//! ```

use crate::ops::{sigmoid, silu};

use super::hparams::Qwen4Hparams;
use super::norm::grouped_rms_norm;
use super::weights::HcWeights;

pub struct HcMix {
    /// Block input `[T][n_embd]`.
    pub cur: Vec<f32>,
    /// Scatter logits `[T][hc]` (empty for the output mixer).
    pub inject: Vec<f32>,
}

/// Mix the streams `res` (`[T][hc][n_embd]`).
pub fn hc_mix(hp: &Qwen4Hparams, w: &HcWeights, res: &[f32], n_tok: usize) -> HcMix {
    let (ne, hc) = (hp.n_embd, hp.hc);
    let inv = 1.0 / hc as f32;
    let xn = grouped_rms_norm(res, &w.norm, ne, hp.eps);
    let mut lo = w.down.matmul(&xn, n_tok);
    lo.iter_mut().for_each(|v| *v = silu(*v * inv));
    let gate = w.up.matmul(&lo, n_tok);
    let mut cur = vec![0.0f32; n_tok * ne];
    for (t, c) in cur.chunks_exact_mut(ne).enumerate() {
        let (x, g) = (&xn[t * hc * ne..][..hc * ne], &gate[t * hc * ne..][..hc * ne]);
        for s in 0..hc {
            for i in 0..ne {
                c[i] += x[s * ne + i] * sigmoid(g[s * ne + i]);
            }
        }
        c.iter_mut().for_each(|v| *v *= inv);
    }
    let inject = match &w.inject {
        Some(m) => {
            let mut v = m.matmul(&xn, n_tok);
            v.iter_mut().for_each(|x| *x *= inv);
            v
        }
        None => Vec::new(),
    };
    HcMix { cur, inject }
}

/// `res_s += 2 sigmoid(inject_s) * out` for every token and stream.
pub fn hc_combine(hp: &Qwen4Hparams, res: &mut [f32], out: &[f32], inject: &[f32]) {
    let (ne, hc) = (hp.n_embd, hp.hc);
    for (t, r) in res.chunks_exact_mut(hc * ne).enumerate() {
        let o = &out[t * ne..][..ne];
        for s in 0..hc {
            let w = 2.0 * sigmoid(inject[t * hc + s]);
            r[s * ne..][..ne].iter_mut().zip(o).for_each(|(r, &o)| *r += o * w);
        }
    }
}

/// The initial streams: `hc` copies of each embedding.
pub fn hc_init(hp: &Qwen4Hparams, emb: &[f32]) -> Vec<f32> {
    emb.chunks_exact(hp.n_embd).flat_map(|e| std::iter::repeat_n(e, hp.hc).flatten().copied()).collect()
}
