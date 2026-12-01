//! PTQ1_0 linear: launch planning for the two regimes.
//!
//! * `n_tok < mma_min_tokens`: `ptq_matvec` (exact f32 table-lookup mat-vec,
//!   one launch per token) + `ptq_reduce`.
//! * otherwise: `ptq_mma` (tensor-core tiles, activations rounded to f16).

use super::{Arg, NvBackend, PtqLayout};
use crate::ptq::{BLOCK_BYTES, QK};
use crate::{Error, PtqMat, Result, View};

/// Launch geometry of the table-lookup mat-vec for one matrix shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatvecPlan {
    /// threads per CTA (multiple of 256)
    pub threads: u32,
    /// rows per thread (1..=8); a CTA owns `threads * nj` rows
    pub nj: u32,
    /// k-blocks per CTA (walked sequentially, tables rebuilt per block)
    pub kc: u32,
}

/// Optional overrides for the planner (0 = automatic); used by the bench to
/// sweep the geometry.
#[derive(Clone, Copy, Debug, Default)]
pub struct MatvecTune {
    pub threads: u32,
    pub nj: u32,
    pub kc: u32,
    /// bench only: 1 = skip the mat-vec launch, 2 = skip the reduce launch
    pub skip: u32,
}

impl NvBackend {
    /// Geometry heuristic, tuned on the RTX 3080 (68 SMs; see the bench).
    pub fn plan_matvec(&self, rows: usize, bpr: usize) -> MatvecPlan {
        let tune = self.mv_tune;
        let threads = if tune.threads != 0 { tune.threads } else { 512 };
        let t = threads as usize;
        // rows per thread: as many as possible (amortises the table build over
        // more rows). Thread-rows past the end are clamped re-reads of the
        // last row (cached, compute only), so up to ~20 % waste is cheaper
        // than a smaller nj.
        let nj = if tune.nj != 0 {
            tune.nj as usize
        } else {
            let mut best = 1;
            let mut best_waste = usize::MAX;
            for nj in (1..=8).rev() {
                let n_rc = rows.div_ceil(t * nj);
                let waste = n_rc * t * nj - rows;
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
        let n_rc = rows.div_ceil(t * nj);
        let kc = if tune.kc != 0 {
            tune.kc as usize
        } else {
            // ~1.4 CTAs per SM: fewer, longer CTAs mean fewer partial sums
            // (4 bytes written per 28*kc weight bytes) at full SM coverage
            let target = self.info.sm_count as usize * 7 / 5;
            ((n_rc * bpr + target / 2) / target).max(1)
        };
        MatvecPlan { threads, nj: nj as u32, kc: kc.min(bpr) as u32 }
    }

    /// Bench only: raw sequential-read throughput probe (`bench_read`).
    pub fn bench_read(&mut self, buf: crate::Buf, n_rec: usize, out: crate::Buf, threads: u32, rec_per_thread: u32) -> Result<()> {
        let p = self.ptr(buf.into(), n_rec * 28)?;
        let n_thr = n_rec / rec_per_thread as usize;
        let po = self.ptr(out.into(), n_thr * 4)?;
        self.launch_1d("bench_read", n_thr, threads, &[Arg::Ptr(p), Arg::U32((n_thr * rec_per_thread as usize) as u32), Arg::Ptr(po), Arg::U32(rec_per_thread)])
    }

    /// Override the mat-vec geometry (bench / tuning only).
    pub fn set_matvec_tune(&mut self, t: MatvecTune) {
        self.mv_tune = t;
    }

    fn ptq_strides(&self, w: &PtqMat) -> Result<(u64, u64)> {
        let bpr = w.cols / QK;
        match self.ptq_layouts.get(&w.buf.0) {
            Some(PtqLayout::RowMajor) => Ok(((bpr * BLOCK_BYTES) as u64, BLOCK_BYTES as u64)),
            Some(PtqLayout::BlockMajor) => Ok((BLOCK_BYTES as u64, (w.rows * BLOCK_BYTES) as u64)),
            None => Err(Error::Shape("linear_ptq1_0: matrix was not created by load_ptq1_0 on this backend".into())),
        }
    }

    pub(crate) fn linear_ptq1_0_impl(&mut self, w: &PtqMat, x: View, y: View, n_tok: usize) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        let (rows, cols) = (w.rows, w.cols);
        let bpr = cols / QK;
        let pw = self.ptr(w.buf.into(), rows * bpr * BLOCK_BYTES)?;
        let px = self.ptr_f32(x, n_tok * cols)?;
        let py = self.ptr_f32(y, n_tok * rows)?;
        let (row_stride, blk_stride) = self.ptq_strides(w)?;
        if n_tok >= self.opts.mma_min_tokens {
            return self.linear_mma(pw, px, py, rows, bpr, row_stride, blk_stride, n_tok);
        }
        let plan = self.plan_matvec(rows, bpr);
        let n_kc = bpr.div_ceil(plan.kc as usize);
        let n_rc = rows.div_ceil((plan.threads * plan.nj) as usize);
        let part = self.scratch("ptq_part", n_kc * rows * 4)?;
        let pp = self.ptr(part.into(), n_kc * rows * 4)?;
        let skip = self.mv_tune.skip;
        for t in 0..n_tok {
            if skip != 1 {
            self.launch(
                "ptq_matvec",
                (n_kc as u32, n_rc as u32),
                plan.threads,
                0,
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
                ],
            )?;
            }
            if skip != 2 {
            self.launch_1d(
                "ptq_reduce",
                rows,
                256,
                &[Arg::Ptr(pp), Arg::Ptr(py + (t * rows * 4) as u64), Arg::U32(rows as u32), Arg::U32(n_kc as u32)],
            )?;
            }
        }
        Ok(())
    }

    /// Tensor-core path: activations to saturated f16, then `ptq_mma` over a
    /// (row tile) x (token tile) grid.
    #[allow(clippy::too_many_arguments)]
    fn linear_mma(&mut self, pw: u64, px: u64, py: u64, rows: usize, bpr: usize, row_stride: u64, blk_stride: u64, n_tok: usize) -> Result<()> {
        let k = bpr * QK;
        let xh = self.scratch("ptq_xh", n_tok * k * 2)?;
        let pxh = self.ptr(xh.into(), n_tok * k * 2)?;
        self.launch_1d("xh_prepare", n_tok * k, 256, &[Arg::Ptr(px), Arg::Ptr(pxh), Arg::U32((n_tok * k) as u32)])?;
        // 8 tokens per B fragment, up to 8 fragments (64 tokens) per CTA
        let nfrag = n_tok.div_ceil(8).min(8);
        let tok_tiles = n_tok.div_ceil(8 * nfrag);
        let threads = 256u32; // 8 warps = 128 rows per CTA
        let row_tiles = rows.div_ceil(threads as usize / 2);
        self.launch(
            "ptq_mma",
            (row_tiles as u32, tok_tiles as u32),
            threads,
            0,
            &[
                Arg::Ptr(pw),
                Arg::Ptr(pxh),
                Arg::Ptr(py),
                Arg::U32(rows as u32),
                Arg::U32(bpr as u32),
                Arg::Ptr(row_stride),
                Arg::Ptr(blk_stride),
                Arg::U32(n_tok as u32),
                Arg::U32(nfrag as u32),
            ],
        )
    }
}
