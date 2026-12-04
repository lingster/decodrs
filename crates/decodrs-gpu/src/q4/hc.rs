//! The hyper-connection mixer on **quantized** projections (Qwen4-35B-A3B
//! stores `hc_*_down_inject` as Q8_0 and `hc_*_up` as Q6_K): the same
//! computation as [`super::Q4Mix`] (spec 5.1), with the down / inject / up
//! products as quantized linears, and the rest as three small glue ops.
//!
//! ```text
//! q4_hc_pre:   [add]  res[t][s] += out[t] * 2 sigmoid(inj_prev[t][s])        (written back)
//!                     xn[t]      = gnorm_{norm}(res[t])                         [hc][n]
//! linear_q:           lo_raw = down xn,  inj_raw = inject xn                    [rank], [hc]
//! q4_hc_lo:           lo = silu(lo_raw * (1/hc)),  inj = inj_raw * (1/hc)
//! linear_q:           g = up lo                                                 [hc][n]
//! q4_hc_post:         cur[t] = ( sum_{s in order} xn_s * sigmoid(g_s) ) * (1/hc) [n]
//! ```
//! [`super::Qwen4Ops::q4_mix_q`] is that composition by default; a backend
//! may fuse it. The CPU definition is exact f32 products (as `linear_q`).

use super::{Q4Add, Qwen4Ops};
use crate::{QLinear, QMat, Result, View};

/// [`super::Qwen4Ops::q4_hc_pre`]: the combine (optional) and the grouped norm.
#[derive(Clone, Copy, Debug)]
pub struct Q4HcPre {
    pub n_rows: usize,
    pub n: usize,
    pub hc: usize,
    /// `[R][hc][n]` streams; written only when `add` is given.
    pub res: View,
    pub add: Option<Q4Add>,
    /// f32 `[hc * n]` grouped-norm gamma.
    pub norm: View,
    /// Out: `[R][hc * n]`.
    pub xn: View,
    pub eps: f32,
}

/// [`super::Qwen4Ops::q4_hc_lo`], in place: `lo[t][i] = silu(lo[t][i] * (1/hc))`
/// for `i < rank`, and `inj[t][s] *= 1/hc` when `inj` is given.
#[derive(Clone, Copy, Debug)]
pub struct Q4HcLo {
    pub n_rows: usize,
    pub rank: usize,
    pub hc: usize,
    /// `[R][rank]`.
    pub lo: View,
    /// `[R][hc]`.
    pub inj: Option<View>,
}

/// [`super::Qwen4Ops::q4_hc_post`]: `cur[t] = (sum_s xn[t][s] * sigmoid(g[t][s])) * (1/hc)`,
/// streams summed in order 0..hc.
#[derive(Clone, Copy, Debug)]
pub struct Q4HcPost {
    pub n_rows: usize,
    pub n: usize,
    pub hc: usize,
    /// `[R][hc * n]` each.
    pub xn: View,
    pub g: View,
    /// Out: `[R][n]`.
    pub cur: View,
}

/// [`super::Qwen4Ops::q4_mix_q`]: [`super::Q4Mix`] with quantized
/// projections; `xn`, `lo`, `g` are scratch the caller provides.
#[derive(Clone, Copy, Debug)]
pub struct Q4MixQ {
    pub n_rows: usize,
    pub n: usize,
    pub hc: usize,
    pub res: View,
    pub add: Option<Q4Add>,
    pub norm: View,
    /// `rank` rows of `hc * n`; `hc` rows of `hc * n` (absent on the output
    /// mixer); `hc * n` rows of `rank`.
    pub down: QMat,
    pub inject: Option<QMat>,
    pub up: QMat,
    /// Out: `[R][n]` block input, `[R][hc]` combine logits (when `inject`;
    /// may be the same memory as `add.inj`).
    pub cur: View,
    pub inj: View,
    /// Scratch: `[R][hc * n]`, `[R][rank]`, `[R][hc * n]`.
    pub xn: View,
    pub lo: View,
    pub g: View,
    pub eps: f32,
}

/// The default [`super::Qwen4Ops::q4_mix_q`]: pre, the down / inject
/// products, lo, the up product, post.
pub fn mix_q_composed<B: Qwen4Ops + ?Sized>(be: &mut B, a: &Q4MixQ) -> Result<()> {
    let (nr, n, hc) = (a.n_rows, a.n, a.hc);
    be.q4_hc_pre(&Q4HcPre { n_rows: nr, n, hc, res: a.res, add: a.add, norm: a.norm, xn: a.xn, eps: a.eps })?;
    let mut ops = vec![QLinear { w: a.down, x: a.xn, y: a.lo }];
    if let Some(w) = a.inject {
        ops.push(QLinear { w, x: a.xn, y: a.inj });
    }
    be.linear_q_many(&ops, nr)?;
    be.q4_hc_lo(&Q4HcLo { n_rows: nr, rank: a.down.rows, hc, lo: a.lo, inj: a.inject.map(|_| a.inj) })?;
    be.linear_q(&a.up, a.lo, a.g, nr)?;
    be.q4_hc_post(&Q4HcPost { n_rows: nr, n, hc, xn: a.xn, g: a.g, cur: a.cur })
}
