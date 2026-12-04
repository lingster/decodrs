//! Device operations of the `qwen3` forward pass (Qwen3-0.6B) for **many
//! sequences per call**: the dense 16-bit or Q8_0 linears with their fused
//! norm and epilogues, the attention prep (per-head norms, RoPE, K/V append)
//! and paged attention. The row model, [`InkRows`] and [`KvPages`] are
//! Inkling's (`crate::ink`): every op takes the rows of a pass, and a row's
//! result depends on its own inputs and its own sequence only, bit for bit,
//! never on the other rows of the call or how the call was cut. The CPU
//! implementation (`cpu_q3/`) is the definition of correct; device kernels
//! may differ from it in rounding (summation order) only.
//!
//! A layer is six calls:
//!
//! ```text
//! qkv = q3_linear(Wqkv, x, norm = attn_norm)                  [R][nq + 2 nkv]
//! q3_prep(qkv -> q; k, v -> pages)                             per-head norms, RoPE, append
//! o   = q3_attention(q, pages)                                 [R][nq]
//! x  += q3_linear(Wo, o)                                       add epilogue
//! a   = q3_linear(Wgate|up, x, norm = ffn_norm)                SwiGLU epilogue, [R][n_ff]
//! x  += q3_linear(Wdown, a)
//! ```

pub mod ops;

pub use ops::{q3_linear_composed, Qwen3Ops};

use crate::ink::{InkRows, KvPages};
use crate::{DType, QMat, View};

/// A dense 16-bit matrix on the backend, as stored in the file: `rows`
/// rows of `cols` F16 or BF16 values, row-major. A **GLU** matrix
/// (`glu == true`) holds a gate matrix and an up matrix of `rows / 2` rows
/// each, the gate rows first; its product is `silu(gate x) * (up x)`.
#[derive(Clone, Copy, Debug)]
pub struct HMat {
    pub buf: crate::Buf,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub glu: bool,
}

/// A weight of a [`Q3Linear`].
#[derive(Clone, Copy, Debug)]
pub enum Q3Mat {
    /// 16-bit dense, see [`HMat`].
    Half(HMat),
    /// Q8_0 ([`crate::Backend::load_qmat`]): a plain matrix, or a GLU pair
    /// `(gate, up)` of the same shape.
    Q8(QMat),
    Q8Glu(QMat, QMat),
}

impl Q3Mat {
    /// Input width.
    pub fn cols(&self) -> usize {
        match self {
            Q3Mat::Half(h) => h.cols,
            Q3Mat::Q8(q) | Q3Mat::Q8Glu(q, _) => q.cols,
        }
    }

    /// Output width (the GLU product's, for a GLU matrix).
    pub fn out(&self) -> usize {
        match self {
            Q3Mat::Half(h) if h.glu => h.rows / 2,
            Q3Mat::Half(h) => h.rows,
            Q3Mat::Q8(q) | Q3Mat::Q8Glu(q, _) => q.rows,
        }
    }

    pub fn is_glu(&self) -> bool {
        matches!(self, Q3Mat::Half(HMat { glu: true, .. }) | Q3Mat::Q8Glu(..))
    }

    /// f32 scratch a [`Q3Linear`] of `n_rows` rows needs in `tmp`, with a
    /// fused norm or not, adding to `y` or not.
    pub fn tmp_floats(&self, n_rows: usize, norm: bool, add: bool) -> usize {
        n_rows * (if norm { self.cols() } else { 0 } + if add || self.is_glu() { 3 * self.out() } else { 0 })
    }
}

/// [`Qwen3Ops::q3_linear`], per row `t`:
///
/// ```text
/// x' = norm ? x[t] / sqrt(mean(x[t]^2) + eps) * norm : x[t]
/// p  = W x'                           (GLU: p = silu(gate x') * (up x'))
/// y[t] = add ? y[t] + p : p
/// ```
///
/// Arithmetic of `W x'`: for a [`Q3Mat::Half`] matrix the input is rounded
/// to the matrix's 16-bit type (round to nearest even) and the exact
/// products are summed in f32 (in an order the backend fixes, never
/// depending on the rows of the call); for Q8_0 the input is rounded as
/// [`crate::qmat::arith`] defines. `y` must not overlap `x`.
#[derive(Clone, Copy, Debug)]
pub struct Q3Linear<'a> {
    pub w: &'a Q3Mat,
    /// `[n_rows][cols]` f32.
    pub x: View,
    pub n_rows: usize,
    /// `[cols]` f32 RMS-norm weight, or `None`.
    pub norm: Option<View>,
    pub eps: f32,
    pub add: bool,
    /// `[n_rows][out]` f32.
    pub y: View,
    /// Scratch of [`Q3Mat::tmp_floats`] f32 (a backend may not use it).
    pub tmp: View,
    /// `y` is read only by the very next `q3_linear` call, as its `x`,
    /// without a norm, through a [`Q3Mat::Half`] matrix of this matrix's
    /// type, and that call sets [`Self::x_carried`]: a backend may then
    /// leave `y` unwritten and hand the product on already rounded to that
    /// type (the same rounding of the same values, so the same bits).
    pub y_carried: bool,
    /// `x` is the `y` of the previous `q3_linear` call, which set
    /// [`Self::y_carried`].
    pub x_carried: bool,
}

/// [`Qwen3Ops::q3_prep`]: everything between the q/k/v product and
/// attention, per row `t` at position `p` and head `h`:
///
/// ```text
/// q[t][h] = rope(rms_hd(qkv_q[t][h]) * q_norm, p)       f32 out
/// k       = rope(rms_hd(qkv_k[t][h]) * k_norm, p)       f16 to the pages
/// v       = qkv_v[t][h]                                 f16 to the pages
/// ```
///
/// `rms_hd(x) = x / sqrt(mean(x^2) + eps)` over one head; `rope` rotates the
/// pairs `(x[i], x[i + hd/2])` by `rope[p][i] = (cos, sin)` (NeoX pairing).
#[derive(Clone, Copy, Debug)]
pub struct Q3Prep<'a> {
    pub rows: &'a InkRows,
    /// `[R][n_head * hd + 2 * n_head_kv * hd]`: raw q | k | v.
    pub qkv: View,
    /// `[R][n_head * hd]` out.
    pub q: View,
    /// `[hd]` f32 each.
    pub q_norm: View,
    pub k_norm: View,
    /// f32 `[n_pos][hd / 2][2]`: `(cos, sin)` per position and pair.
    pub rope: View,
    pub n_pos: usize,
    pub kv: KvPages,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub hd: usize,
    pub eps: f32,
}

/// [`Qwen3Ops::q3_attention`], per row `t` at `p`, head `h`, kv head
/// `g = h / (n_head / n_head_kv)`, over the row's sequence's positions
/// `j <= p`: `out[t][h] = sum_j softmax_j(<q[t][h], K_j[g]> * scale) V_j[g]`.
///
/// The first `decode_rows` sequences have one row each and those rows are
/// generated tokens (`RowKind::Decode`): a backend may give them an
/// arithmetic of their own (summation order), the same for every decode
/// row whatever else is in the call; the other rows (prompt rows) keep
/// theirs, the same at any cut of the prompt.
///
/// On the NVIDIA backend decode rows take `q3_attn_dec` (f32 throughout)
/// with `NvBackend::set_q3_attn_dec(Some(false))` / `DECODRS_Q3_ATTN_DEC=old`,
/// and by default `q3_attn_dm`: the same two-part f16 tensor-core arithmetic as prompt rows
/// (keys in chunks of 512 and blocks of 64 absolute positions, chunks merged
/// in order; `kernels/q3_attn_dm.ptx`), within the f32 bound of the exact
/// softmax; chunks below `shared_keys` are read once per group of 8 rows,
/// which changes loads only, never a row's bits;
/// prompt rows take `q3_attn_pf` on the tensor cores: q and the
/// probabilities each carried as two f16 parts (~2^-22 relative), keys in
/// blocks of 64 absolute positions, f32 accumulation (the arithmetic is in
/// `kernels/q3_attn_pf.ptx`), within summation order and ex2.approx of the
/// f32 kernels.
#[derive(Clone, Copy, Debug)]
pub struct Q3Attn<'a> {
    pub rows: &'a InkRows,
    /// `[R][n_head][hd]` f32.
    pub q: View,
    pub kv: KvPages,
    /// `[R][n_head * hd]` f32.
    pub out: View,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub hd: usize,
    pub scale: f32,
    /// As [`crate::ink::InkAttn::shared_keys`]: a hint, results do not depend on it.
    pub shared_keys: usize,
    /// Leading single-row decode sequences (see above).
    pub decode_rows: usize,
    /// `out` is read only by the very next `q3_linear` call, as its `x`
    /// (with [`Q3Linear::x_carried`]), without a norm, through a
    /// [`Q3Mat::Half`] matrix of this type: a backend may then leave `out`
    /// unwritten and hand the result on rounded to that type (the same
    /// rounding of the same values, so the same bits). `None`: `out` is written.
    pub carry: Option<crate::DType>,
}
