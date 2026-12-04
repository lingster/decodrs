//! [`NvBackend`]'s gate/up products with ggml's SiLU GLU
//! (`Backend::linear_q_experts_glu`, `Backend::linear_q_glu`): few rows run
//! the `*_mv_glu` kernels (gate tile and up tile in one CTA, `silu_mul`'s
//! instructions on the two sums, the product never written); many rows
//! the product into a scratch buffer, then `glu_split`. Either way the
//! bits of `linear_q_experts` / `linear_q` then `silu_mul` per row.

use super::qmat::{Epi, Pairs, QKernels};
use super::qnames::{kernel, QVar};
use super::{Arg, NvBackend};
use crate::{QMat, Result, View};

impl NvBackend {
    /// The fused few-row kernel serves this call.
    fn glu_fused(&self, w: &QMat, experts: bool, n_rows: usize) -> bool {
        self.q_kind(w.fmt, w.rows, experts, n_rows) == QKernels::Mv && w.rows % 64 == 0 && kernel(w.fmt, QVar::MvGlu).is_some()
    }

    pub(crate) fn linear_q_experts_glu_impl(&mut self, w: &QMat, x: View, ids: View, k: usize, act: View, n_rows: usize) -> Result<()> {
        let n = n_rows * k;
        if n == 0 {
            return Ok(());
        }
        let nff = w.rows / 2;
        if !self.glu_fused(w, true, n_rows) {
            let gu = self.scratch("q_glu_gu", n * w.rows * 4)?;
            self.linear_q_experts_impl(w, x, false, ids, k, gu.into(), n_rows)?;
            return self.glu_split(gu.into(), act, n, nff);
        }
        let pid = self.ptr(ids, n * 4)?;
        let py = self.ptr_f32(act, n * nff)?;
        let pairs = Pairs { ids: pid, n, xdiv: k, rows: n_rows, epi: Epi::Glu };
        self.q_run(w, x, n_rows, &pairs, py)
    }

    pub(crate) fn linear_q_glu_impl(&mut self, w: &QMat, x: View, act: View, n_rows: usize) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let nff = w.rows / 2;
        if w.n_mat != 1 || !self.glu_fused(w, false, n_rows) {
            let gu = self.scratch("q_glu_gu", n_rows * w.rows * 4)?;
            self.linear_q_impl(w, x, gu.into(), n_rows)?;
            return self.glu_split(gu.into(), act, n_rows, nff);
        }
        let py = self.ptr_f32(act, n_rows * nff)?;
        let pairs = Pairs { ids: 0, n: n_rows, xdiv: 1, rows: n_rows, epi: Epi::Glu };
        self.q_run(w, x, n_rows, &pairs, py)
    }

    /// `act[p][i] = silu_mul(gu[p][i], gu[p][nff + i])`, `p < n`.
    fn glu_split(&mut self, gu: View, act: View, n: usize, nff: usize) -> Result<()> {
        let pg = self.ptr_f32(gu, n * 2 * nff)?;
        let pa = self.ptr_f32(act, n * nff)?;
        self.launch_1d("glu_split", n * nff, 256, &[Arg::Ptr(pg), Arg::Ptr(pa), Arg::U32(nff as u32), Arg::U32((n * nff) as u32)])
    }
}
