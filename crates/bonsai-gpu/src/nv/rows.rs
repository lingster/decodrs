//! Multi-sequence serving: the exact PTQ1_0 mat-vec for 3..16 rows of a pass
//! in one read of the weights (`kernels/ptq_rows.ptx`).
//!
//! Each row's result is bit-identical to a one-row launch of `ptq_matvec`
//! (and so to `ptq_matvec2`), whatever else is in the pass: the regime is a
//! property of the row, not of the pass (docs/agentic-serving.md, "the
//! correctness rule").

use super::linear::{MatvecPlan, MatvecTune};
use super::{Arg, NvBackend};
use crate::ptq::QK;
use crate::Result;

/// Most rows one launch of the multi-row kernel takes.
pub const ROWS_MAX: usize = 16;
/// Shared memory per group of four columns (`RW_GSZ` in the kernel).
const ROWS_GSZ: u32 = 14976;

/// The kernel variant for `n` (1..=16) rows: (name, columns, most rows per
/// thread `NJMAX`).
fn variant(n: usize) -> (&'static str, usize, usize) {
    match n {
        0..=4 => ("ptq_rows4", 4, 12),
        5..=8 => ("ptq_rows8", 8, 6),
        9..=12 => ("ptq_rows12", 12, 4),
        _ => ("ptq_rows16", 16, 3),
    }
}

impl NvBackend {
    /// Launch geometry of the multi-row mat-vec for `n` rows of a
    /// `rows x (128*bpr)` matrix. `kc` is always the one-column plan's (it
    /// fixes the summation order, see `plan_matvec2`); threads per CTA and
    /// matrix rows per thread are free.
    pub fn plan_rows(&self, rows: usize, bpr: usize, n: usize) -> MatvecPlan {
        let kc = self.plan_matvec(rows, bpr).kc;
        let (_, _, njmax) = variant(n);
        let tune = self.rows_tune;
        let threads = if tune.threads != 0 { tune.threads } else { 256 };
        let t = threads as usize;
        let nj = if tune.nj != 0 {
            (tune.nj as usize).min(njmax)
        } else {
            // as many matrix rows per thread as possible (amortises the
            // staging), unless that wastes more than a fifth of the launch
            let mut best = 1;
            let mut best_waste = usize::MAX;
            for nj in (1..=njmax).rev() {
                let waste = rows.div_ceil(t * nj) * t * nj - rows;
                if waste * 5 <= rows {
                    best = nj;
                    break;
                }
                if waste < best_waste {
                    best_waste = waste;
                    best = nj;
                }
            }
            best
        };
        MatvecPlan { threads, nj: nj as u32, kc }
    }

    /// Override the multi-row mat-vec geometry (bench / tuning only; `kc` is
    /// ignored).
    pub fn set_rows_tune(&mut self, t: MatvecTune) {
        self.rows_tune = t;
    }

    /// `n_tok` columns, up to [`ROWS_MAX`] per pass over the weights.
    /// Arguments as prepared by `linear_ptq1_0_impl`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_rows(&mut self, pw: u64, px: u64, py: [u64; 3], seg_rows: [usize; 3], rows: usize, bpr: usize, row_stride: u64, blk_stride: u64, n_tok: usize, pa: u64) -> Result<()> {
        let cols = bpr * QK;
        let kc = self.plan_matvec(rows, bpr).kc as usize;
        let n_kc = bpr.div_ceil(kc);
        let pstride = n_kc * rows * 4;
        let nmax = n_tok.min(ROWS_MAX);
        let part = self.scratch("ptq_rows_part", nmax * pstride)?;
        let pp = self.ptr(part.into(), nmax * pstride)?;
        let (r0, r1) = (seg_rows[0], seg_rows[0] + seg_rows[1]);
        let mut t = 0;
        while t < n_tok {
            let n = (n_tok - t).min(ROWS_MAX);
            let (name, nc, _) = variant(n);
            let plan = self.plan_rows(rows, bpr, n);
            let smem = (nc as u32 / 4) * ROWS_GSZ;
            if smem > 48 * 1024 && !self.rows_smem_set {
                self.set_max_smem(name, smem)?;
                self.rows_smem_set = true;
            }
            self.launch(
                name,
                (n_kc as u32, rows.div_ceil((plan.threads * plan.nj) as usize) as u32),
                plan.threads,
                smem,
                &[
                    Arg::Ptr(pw),
                    Arg::Ptr(px + (t * cols * 4) as u64),
                    Arg::Ptr(pp),
                    Arg::U32(rows as u32),
                    Arg::U32(bpr as u32),
                    Arg::Ptr(row_stride),
                    Arg::Ptr(blk_stride),
                    Arg::U32(plan.kc),
                    Arg::U32(plan.nj),
                    Arg::Ptr((cols * 4) as u64),
                    Arg::Ptr(pstride as u64),
                    Arg::U32(n as u32),
                ],
            )?;
            self.launch(
                "ptq_reduce_n",
                (rows.div_ceil(256) as u32, n as u32),
                256,
                0,
                &[
                    Arg::Ptr(pp),
                    Arg::Ptr(py[0] + (t * seg_rows[0] * 4) as u64),
                    Arg::Ptr(py[1] + (t * seg_rows[1] * 4) as u64),
                    Arg::Ptr(py[2] + (t * seg_rows[2] * 4) as u64),
                    Arg::U32(rows as u32),
                    Arg::U32(n_kc as u32),
                    Arg::U32(r0 as u32),
                    Arg::U32(r1 as u32),
                    Arg::Ptr(if pa == 0 { 0 } else { pa + (t * rows * 4) as u64 }),
                    Arg::Ptr(pstride as u64),
                ],
            )?;
            t += n;
        }
        Ok(())
    }
}
