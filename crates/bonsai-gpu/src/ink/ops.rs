//! [`InklingOps`]: the `inkling2_loop` ops a backend provides on top of
//! [`Backend`]. Semantics are on the argument types in [`super`]; the CPU
//! backend implements them plainly (`cpu_ink/`), the NVIDIA backend will
//! run them as PTX kernels.

use super::{InkAttn, InkAttnPrep, InkControl, InkConv, InkDense, InkMix, InkRouter};
use crate::{Backend, Error, QLinear, QMat, Result, View};

/// What a backend not (yet) implementing an op returns.
pub fn unimplemented_on_device(op: &str) -> Error {
    Error::Unavailable(format!("{op} is unimplemented on device"))
}

/// Ops of the Inkling-2 pass. Every op takes the rows of a pass; a row's
/// result never depends on the other rows of the call except, for the
/// sequence-dependent ops (`ink_conv`, `ink_attn_prep`, `ink_attention`),
/// earlier rows of its own sequence.
pub trait InklingOps: Backend {
    /// Router: logits, sigmoid, biased top-`k`, normalised weights
    /// ([`InkRouter`]). The ids stay on the device.
    fn ink_router(&mut self, a: &InkRouter) -> Result<()>;

    /// `y[i][j] = beta tanh(g / beta) sigmoid(g) * lbeta tanh(u / lbeta)` with
    /// `g = gu[i][j]`, `u = gu[i][nff + j]`: `gu: [n][2 nff]`, `y: [n][nff]`
    /// (`n` = rows x slots of an expert gate/up product). `lbeta <= 0`: no
    /// `tanh` on `u` (`y = beta tanh(g / beta) sigmoid(g) * u`).
    #[allow(clippy::too_many_arguments)]
    fn ink_situ(&mut self, gu: View, y: View, n: usize, nff: usize, beta: f32, lbeta: f32) -> Result<()>;

    /// The expert gate+up product with SITU applied: with
    /// `gu = linear_q_experts(w, x, false, ids, k)` (`[n_rows][k][rows]`),
    /// `act = ink_situ(gu, n_rows * k, rows / 2, beta, lbeta)`,
    /// `act: [n_rows][k][rows / 2]`. Bit-identical to that pair of calls,
    /// which is the default body; a backend may skip `gu`.
    #[allow(clippy::too_many_arguments)]
    fn ink_experts_situ(&mut self, w: &QMat, x: View, ids: View, k: usize, act: View, n_rows: usize, beta: f32, lbeta: f32) -> Result<()> {
        let n = n_rows * k;
        if n == 0 {
            return Ok(());
        }
        let gu = self.alloc(n * w.rows * 4)?;
        let r = self.linear_q_experts(w, x, false, ids, k, gu.into(), n_rows).and_then(|_| self.ink_situ(gu.into(), act, n, w.rows / 2, beta, lbeta));
        self.free(gu)?;
        r
    }

    /// `linear_q_many(ops)` and `ink_linear_small(small)` of the same
    /// `n_rows` rows (an attention layer's quantized projections and its
    /// small dense ones, sink and conv taps): bit-identical to those two
    /// calls (the default body); a backend may run them in one launch.
    fn ink_linear_q_many_small(&mut self, ops: &[QLinear], small: &[InkDense], n_rows: usize) -> Result<()> {
        self.linear_q_many(ops, n_rows)?;
        self.ink_linear_small(small, n_rows)
    }

    /// Several small F32 / BF16 products of the same `n_rows` rows
    /// ([`InkDense`]), possibly in one launch.
    fn ink_linear_small(&mut self, ops: &[InkDense], n_rows: usize) -> Result<()>;

    /// Depth attention with optional weighted norms ([`InkMix`]).
    fn ink_mix(&mut self, a: &InkMix) -> Result<()>;

    /// Loop controllers with optional weighted norms ([`InkControl`]): every
    /// element of `a` exactly as if called alone (same bits), possibly in
    /// fewer launches; the elements' outputs must not overlap any input.
    fn ink_control(&mut self, a: &[InkControl]) -> Result<()>;

    /// Short conv with history, residual and the MoE weighted sum ([`super::InkConv`]).
    fn ink_conv(&mut self, a: &InkConv) -> Result<()>;

    /// Conv, clips, norms, tau and the K/V append of an attention layer ([`InkAttnPrep`]).
    fn ink_attn_prep(&mut self, a: &InkAttnPrep) -> Result<()>;

    /// Attention with relative bias and sink over paged K/V, gated ([`InkAttn`]).
    fn ink_attention(&mut self, a: &InkAttn) -> Result<()>;

    /// `y[t][i] = cap tanh(x[t * x_stride + i] / cap)` for `i < n`, `y: [n_rows][n]`
    /// (soft-capped logits, dropping a padded vocabulary's tail).
    #[allow(clippy::too_many_arguments)]
    fn ink_softcap(&mut self, x: View, x_stride: usize, y: View, n_rows: usize, n: usize, cap: f32) -> Result<()>;
}
