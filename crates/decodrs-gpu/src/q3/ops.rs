//! [`Qwen3Ops`]: the `qwen3` ops a backend provides on top of [`Backend`].
//! Semantics are on the argument types in [`super`].

use super::{HMat, Q3Attn, Q3Linear, Q3Mat, Q3Prep};
use crate::{Backend, DType, Result, View};

pub trait Qwen3Ops: Backend {
    /// Kernel launches issued so far, where the backend counts them (the
    /// per-op profile of a pass reports the difference); 0 elsewhere.
    fn q3_launch_count(&self) -> u64 {
        0
    }

    /// Called before the ops of a pass of `rows` rows: a backend may choose
    /// how it issues the pass's work (never what the work computes).
    fn q3_begin_pass(&mut self, _rows: usize) -> Result<()> {
        Ok(())
    }

    /// Take a dense 16-bit matrix as stored: `parts` are the row-major bytes
    /// of matrices of `cols` columns (`dtype` F16 or BF16), concatenated by
    /// rows. `glu`: two parts, gate then up, of the same shape.
    fn q3_load_half(&mut self, dtype: DType, parts: &[&[u8]], cols: usize, glu: bool) -> Result<HMat> {
        if dtype == DType::F32 || cols == 0 || parts.iter().any(|p| p.len() % (cols * 2) != 0) || (glu && (parts.len() != 2 || parts[0].len() != parts[1].len())) {
            return Err(crate::Error::Shape("q3_load_half: 16-bit parts of whole rows (a GLU pair of equal shape)".into()));
        }
        let bytes: usize = parts.iter().map(|p| p.len()).sum();
        let buf = self.alloc(bytes)?;
        let mut off = 0;
        for p in parts {
            self.upload(buf.at(off), p)?;
            off += p.len();
        }
        Ok(HMat { buf, dtype, rows: bytes / (cols * 2), cols, glu })
    }

    /// The linear with its fused norm and epilogue ([`Q3Linear`]).
    fn q3_linear(&mut self, a: &Q3Linear) -> Result<()>;

    /// Embedding rows: `y[t] = W[ids[t]]` as f32 (`[n][cols]`), `ids` given
    /// both on the host and on the device (`u32 [n]`).
    fn q3_embed(&mut self, w: &Q3Mat, ids: &[u32], ids_dev: View, y: View) -> Result<()>;

    /// RMS norm of rows: `y[r] = x[i] / sqrt(mean(x[i]^2) + eps) * w` with
    /// `i = idx[r]` (device `u32 [n_rows]`) or `i = r`; `x, y` rows of `width`.
    #[allow(clippy::too_many_arguments)]
    fn q3_rms_rows(&mut self, x: View, idx: Option<View>, n_rows: usize, width: usize, w: View, eps: f32, y: View) -> Result<()>;

    /// Per-head norms, RoPE and the K/V append ([`Q3Prep`]).
    fn q3_prep(&mut self, a: &Q3Prep) -> Result<()>;

    /// Causal paged attention of the rows ([`Q3Attn`]).
    fn q3_attention(&mut self, a: &Q3Attn) -> Result<()>;
}

/// [`Qwen3Ops::q3_linear`] from [`Backend`] ops: `norm`, `linear_dense` /
/// `linear_q(_many)`, `silu_mul`, `add`, through `a.tmp`. The plain f32
/// dense product does not round the input to 16 bits: within rounding of
/// the definition, not equal to it.
pub fn q3_linear_composed<B: Backend + ?Sized>(be: &mut B, a: &Q3Linear) -> Result<()> {
    let (n, cols, out) = (a.n_rows, a.w.cols(), a.w.out());
    if n == 0 {
        return Ok(());
    }
    let x = match a.norm {
        Some(w) => {
            be.norm(crate::NormKind::Rms, a.x, cols, a.tmp, n, cols, Some(w), a.eps)?;
            a.tmp
        }
        None => a.x,
    };
    let p0 = a.tmp.add_f32(if a.norm.is_some() { n * cols } else { 0 });
    let (p1, p2) = (p0.add_f32(n * out), p0.add_f32(2 * n * out));
    let prod = if a.add || a.w.is_glu() { p0 } else { a.y };
    match a.w {
        Q3Mat::Half(h) if h.glu => {
            let half = h.rows / 2 * h.cols * 2;
            be.linear_dense(h.buf.into(), h.dtype, h.rows / 2, cols, x, p1, n)?;
            be.linear_dense(h.buf.at(half), h.dtype, h.rows / 2, cols, x, p2, n)?;
        }
        Q3Mat::Half(h) => be.linear_dense(h.buf.into(), h.dtype, h.rows, cols, x, prod, n)?,
        Q3Mat::Q8(q) => be.linear_q(q, x, prod, n)?,
        Q3Mat::Q8Glu(g, u) => be.linear_q_many(&[crate::QLinear { w: *g, x, y: p1 }, crate::QLinear { w: *u, x, y: p2 }], n)?,
    }
    if a.w.is_glu() {
        let dst = if a.add { p0 } else { a.y };
        be.silu_mul(p1, p2, dst, n * out)?;
    }
    if a.add {
        be.add(a.y, p0, a.y, n * out)?;
    }
    Ok(())
}
