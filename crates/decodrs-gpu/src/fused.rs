//! The decode-pass ops that stand for a fixed sequence of other ops: their
//! arguments and the sequences themselves. A backend may run one in fewer
//! launches as long as every value equals the sequence's, bit for bit.

use crate::{Backend, DType, PtqMat, Result, View};

/// [`Backend::sigmoid_fold`] as the two ops it stands for.
#[allow(clippy::too_many_arguments)]
pub fn sigmoid_fold_unfused<B: Backend + ?Sized>(be: &mut B, gate: View, gate_stride: usize, x: View, y: View, n_tok: usize, n_head: usize, hd: usize, block: usize, signs: Option<View>) -> Result<()> {
    be.sigmoid_mul(gate, gate_stride, x, y, n_tok * n_head, hd)?;
    be.hadamard(y, y, n_tok, n_head * hd, block, signs, false)
}

/// [`Backend::linear_gated_fold`] as the two ops it stands for.
#[allow(clippy::too_many_arguments)]
pub fn linear_gated_fold_unfused<B: Backend + ?Sized>(be: &mut B, w: &PtqMat, x: View, gate: View, up: View, y: View, n_tok: usize, block: usize, signs: Option<View>) -> Result<()> {
    let width = w.rows / 2;
    be.linear_ptq1_0_split(w, x, &[(width, gate), (width, up)], n_tok)?;
    be.gated_fold(up, Some(gate), y, n_tok, width, block, signs, None, None)
}

/// One dense projection of [`GdnIn`]: `y[t][r] = W[r] . h[t]`, `rows` rows.
#[derive(Clone, Copy, Debug)]
pub struct DenseOut {
    pub w: View,
    pub dtype: DType,
    pub rows: usize,
    pub y: View,
}

/// Arguments of [`Backend::gdn_in`]: everything a recurrent layer computes
/// from its normed input before the state update, for `n_tok` tokens.
#[derive(Clone, Copy, Debug)]
pub struct GdnIn<'a> {
    /// the stacked `[q k v ; gate]` projection and its (folded) input
    pub w: &'a PtqMat,
    pub x: View,
    /// out: its first `conv_dim` rows per token (the convolution's input)
    pub q: View,
    /// out: its other rows per token
    pub z: View,
    pub conv_dim: usize,
    /// the plain normed input `[n_tok][e]` of the dense projections
    pub h: View,
    pub e: usize,
    /// one or two dense projections, evaluated in order
    pub dense: &'a [DenseOut],
    /// the convolution, as for [`Backend::conv_silu_spec`] over `conv_rows`
    /// rows at `conv_x` (the rows of `q`, or a longer run that contains them)
    pub conv_x: View,
    pub conv_rows: usize,
    pub pre: Option<View>,
    pub state: View,
    pub kernel: View,
    pub cv: View,
    pub ks: usize,
    pub n_keep: usize,
    pub n_tok: usize,
}

/// [`Backend::gdn_in`] as the ops it stands for.
pub fn gdn_in_unfused<B: Backend + ?Sized>(be: &mut B, a: &GdnIn) -> Result<()> {
    be.linear_ptq1_0_split(a.w, a.x, &[(a.conv_dim, a.q), (a.w.rows - a.conv_dim, a.z)], a.n_tok)?;
    gdn_in_rest(be, a)
}

/// The dense projections and the convolution of [`GdnIn`].
pub fn gdn_in_rest<B: Backend + ?Sized>(be: &mut B, a: &GdnIn) -> Result<()> {
    for d in a.dense {
        be.linear_dense(d.w, d.dtype, d.rows, a.e, a.h, d.y, a.n_tok)?;
    }
    be.conv_silu_spec(a.pre, a.conv_x, a.state, a.kernel, a.cv, a.conv_rows, a.conv_dim, a.ks, a.n_keep)
}

/// `act[p][i] = silu_mul(gu[p][i], gu[p][nff + i])` for `n` rows of a
/// stacked gate/up product (`gu: [n][2 nff]`, `act: [n][nff]`): the GLU
/// step of [`Backend::linear_q_experts_glu`], one `silu_mul` per row.
pub fn glu_rows<B: Backend + ?Sized>(be: &mut B, gu: View, act: View, n: usize, nff: usize) -> Result<()> {
    for p in 0..n {
        let g = gu.add_f32(p * 2 * nff);
        be.silu_mul(g, g.add_f32(nff), act.add_f32(p * nff), nff)?;
    }
    Ok(())
}
