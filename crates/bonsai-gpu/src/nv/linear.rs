//! PTQ1_0 linear: launch planning for the two regimes.
//!
//! * `n_tok < mma_min_tokens`: `ptq_matvec` (exact f32 table-lookup mat-vec,
//!   one launch per token) + `ptq_reduce`; columns are taken two at a time by
//!   `ptq_matvec2` + `ptq_reduce_n`, which read the weights once for both and
//!   give bit-identical results per column.
//! * otherwise: `ptq_mma` (tensor-core tiles, activations rounded to f16).

use super::{Arg, NvBackend, PtqLayout};
use crate::ptq::{BLOCK_BYTES, QK};
use crate::{Error, PtqMat, Result, View};

/// Dynamic shared memory of `ptq_matvec2`: 26 tables of 256 column pairs,
/// plus the A (26 x 32 pairs) and B (26 x 16 pairs) staging areas.
const MV2_SMEM: u32 = 63232;
/// Most rows per thread of `ptq_matvec2` (`NJMAX2` in the kernel).
const MV2_NJMAX: usize = 16;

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
    /// bench only: 1 = skip the mat-vec launch, 2 = skip the reduce launch,
    /// 3 = zero weight strides (every row reads the same block: the
    /// kernel's instruction cost without DRAM traffic or bank conflicts),
    /// 4 = zero block stride (every k-block reads the first one's rows:
    /// real bank conflicts, weights served from L2)
    pub skip: u32,
}

impl NvBackend {
    /// Launch geometry for a `rows x (128*bpr)` matrix.
    ///
    /// The model's own shapes use plans measured on the RTX 3080 with
    /// `bench -- sweep` (the landscape is flat to ~10 % but has scheduling
    /// ripples of a few µs, so the measured optimum is pinned); every other
    /// shape falls back to the heuristic below.
    pub fn plan_matvec(&self, rows: usize, bpr: usize) -> MatvecPlan {
        let tune = self.mv_tune;
        // (rows, bpr) -> (threads, nj, kc), RTX 3080, block-major layout
        const TUNED: &[((usize, usize), (u32, u32, u32))] = &[
            ((34816, 40), (256, 8, 6)),  // ffn_up ++ ffn_gate
            ((17408, 40), (256, 8, 3)),  // ffn_up or ffn_gate alone
            ((5120, 136), (256, 8, 2)),  // ffn_down
            ((16384, 40), (256, 8, 3)),  // attn_qkv ++ attn_gate (gdn)
            ((5120, 48), (256, 4, 2)),   // ssm_out / attn_output
            ((14336, 40), (256, 6, 2)),  // attn_q ++ attn_k ++ attn_v
        ];
        if tune.threads == 0 && tune.nj == 0 && tune.kc == 0 && self.info.sm_count == 68 {
            if let Some((_, (threads, nj, kc))) = TUNED.iter().find(|t| t.0 == (rows, bpr)) {
                return MatvecPlan { threads: *threads, nj: *nj, kc: *kc };
            }
        }
        if tune.threads == 0 && tune.nj == 0 && tune.kc == 0 {
            if let Some(g) = super::tuned::geometry(self.info.sm_count, rows, bpr) {
                return MatvecPlan { threads: g.one.0, nj: g.one.1, kc: g.kc };
            }
        }
        let threads = if tune.threads != 0 { tune.threads } else { 256 };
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
            // ~2 CTAs per SM: fewer, longer CTAs mean fewer partial sums
            // (4 bytes written per 28*kc weight bytes) at full SM coverage
            let target = self.info.sm_count as usize * 2;
            ((n_rc * bpr + target / 2) / target).max(1)
        };
        MatvecPlan { threads, nj: nj as u32, kc: kc.min(bpr) as u32 }
    }

    /// Launch geometry of the two-column mat-vec (`ptq_matvec2`) for a
    /// `rows x (128*bpr)` matrix.
    ///
    /// `kc` is always the one-column plan's: the k-chunking fixes the order
    /// in which a row's blocks are summed, and a column of the two-column
    /// kernel must equal the one-column kernel bit for bit. Threads and rows
    /// per thread are free (one 63 KiB CTA is resident per SM, so the CTAs
    /// are wider than the one-column kernel's).
    pub fn plan_matvec2(&self, rows: usize, bpr: usize) -> MatvecPlan {
        let kc = self.plan_matvec(rows, bpr).kc;
        let tune = self.mv2_tune;
        // (rows, bpr) -> (threads, nj), RTX 3080, block-major layout
        // (bench -- sweep2 full). One CTA is resident per SM, so the best
        // plans are the ones whose CTAs number about 68 and waste no rows.
        const TUNED: &[((usize, usize), (u32, u32))] = &[
            ((34816, 40), (256, 15)), // ffn_up ++ ffn_gate
            ((5120, 136), (512, 10)), // ffn_down
            ((16384, 40), (256, 15)), // attn_qkv ++ attn_gate (gdn)
            ((5120, 48), (256, 10)),  // ssm_out / attn_output
            ((14336, 40), (512, 10)), // attn_q ++ attn_k ++ attn_v
            ((248320, 40), (512, 8)), // output (LM head)
        ];
        if tune.threads == 0 && tune.nj == 0 && self.info.sm_count == 68 {
            if let Some((_, (threads, nj))) = TUNED.iter().find(|t| t.0 == (rows, bpr)) {
                return MatvecPlan { threads: *threads, nj: *nj, kc };
            }
        }
        if tune.threads == 0 && tune.nj == 0 {
            if let Some(g) = super::tuned::geometry(self.info.sm_count, rows, bpr) {
                return MatvecPlan { threads: g.two.0, nj: g.two.1, kc };
            }
        }
        let threads = if tune.threads != 0 { tune.threads } else { 512 };
        let t = threads as usize;
        let nj = if tune.nj != 0 {
            tune.nj as usize
        } else {
            let mut best = 1;
            let mut best_waste = usize::MAX;
            for nj in (1..=MV2_NJMAX).rev() {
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
        MatvecPlan { threads, nj: nj as u32, kc }
    }

    /// Override the two-column mat-vec geometry (bench / tuning only; `kc`
    /// is ignored, see [`plan_matvec2`](Self::plan_matvec2)).
    pub fn set_matvec2_tune(&mut self, t: MatvecTune) {
        self.mv2_tune = t;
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

    /// `outs`: up to 3 `(rows_i, y_i)` segments covering the matrix rows.
    ///
    /// `add`: with a single segment, `[n_tok, rows]` values added to the
    /// product (`y = add + W x`); it may be the output itself.
    pub(crate) fn linear_ptq1_0_impl(&mut self, w: &PtqMat, x: View, outs: &[(usize, View)], n_tok: usize, add: Option<View>) -> Result<()> {
        self.linear_ptq1_0_parts(w, x, outs, n_tok, add, false).map(|_| ())
    }

    /// [`Self::linear_ptq1_0_impl`]; with `defer` and a product the one- or
    /// two-column kernel computes in a single launch, the reduce launch is
    /// left to the caller (a fused kernel that sums the returned partial
    /// sums itself). `None`: the outputs are written as usual.
    pub(crate) fn linear_ptq1_0_parts(&mut self, w: &PtqMat, x: View, outs: &[(usize, View)], n_tok: usize, add: Option<View>, defer: bool) -> Result<Option<super::fuse::Parts>> {
        if n_tok == 0 {
            return Ok(None);
        }
        if add.is_some() && outs.len() != 1 {
            return Err(Error::Shape("linear_ptq1_0: a residual addend needs a single output segment".into()));
        }
        let pa = match add {
            Some(a) => self.ptr_f32(a, n_tok * w.rows)?,
            None => 0,
        };
        let (rows, cols) = (w.rows, w.cols);
        if outs.is_empty() || outs.len() > 3 || outs.iter().map(|o| o.0).sum::<usize>() != rows || outs.iter().any(|o| o.0 == 0) {
            return Err(Error::Shape("linear_ptq1_0: 1..=3 non-empty output segments must cover the matrix rows".into()));
        }
        let bpr = cols / QK;
        let pw = self.ptr(w.buf.into(), rows * bpr * BLOCK_BYTES)?;
        let px = self.ptr_f32(x, n_tok * cols)?;
        // segment ends r0 <= r1 <= rows and base pointers (unused ones repeat the last)
        let mut py = [0u64; 3];
        let mut seg = [0usize; 3];
        for i in 0..3 {
            let (r, v) = outs[i.min(outs.len() - 1)];
            py[i] = self.ptr_f32(v, n_tok * r)?;
            seg[i] = if i < outs.len() { r } else { 0 };
        }
        let r0 = seg[0];
        let r1 = if outs.len() >= 2 { seg[0] + seg[1] } else { rows };
        let r0 = if outs.len() == 1 { rows } else { r0 };
        let (row_stride, blk_stride) = self.ptq_strides(w)?;
        // multi-sequence serving: `linear_ptq1_0_rows` keeps every row exact
        // (the fixed-point regime, `NvOptions::fixed_point`, has no exact rows)
        let exact = !self.opts.fixed_point && (self.rows_exact || n_tok < self.opts.mma_min_tokens);
        let (row_stride, blk_stride) = match self.mv_tune.skip {
            3 if exact => (0, 0),
            // 4: every k-block reads the first one's rows (random bytes, cache resident)
            4 if exact && blk_stride > row_stride => (row_stride, 0),
            _ => (row_stride, blk_stride),
        };
        if !exact {
            if self.opts.act_planes != 0 {
                return self.linear_s4(pw, px, py, (r0, r1), rows, bpr, row_stride, blk_stride, n_tok, pa).map(|_| None);
            }
            if add.is_none() {
                return self.linear_mma(pw, px, py, (r0, r1), rows, bpr, row_stride, blk_stride, n_tok).map(|_| None);
            }
            // batches are not launch-bound: product into scratch, then one add
            let n = n_tok * rows;
            let tmp = self.scratch("lin_add", n * 4)?;
            let pt = self.ptr(tmp.into(), n * 4)?;
            self.linear_mma(pw, px, [pt; 3], (r0, r1), rows, bpr, row_stride, blk_stride, n_tok)?;
            return self.launch_1d("add_f32", n, 256, &[Arg::Ptr(pa), Arg::Ptr(pt), Arg::Ptr(py[0]), Arg::U32(n as u32)]).map(|_| None);
        }
        // multi-sequence serving: three or more exact rows share one pass
        // over the weights (bit-identical per row to the kernels below)
        if n_tok >= self.opts.rows_min_tokens && !matches!(self.mv_tune.skip, 1 | 2) {
            return self.linear_rows(pw, px, py, [r0, r1 - r0, rows - r1], rows, bpr, row_stride, blk_stride, n_tok, pa).map(|_| None);
        }
        let plan = self.plan_matvec(rows, bpr);
        let n_kc = bpr.div_ceil(plan.kc as usize);
        let n_rc = rows.div_ceil((plan.threads * plan.nj) as usize);
        // partial sums: [column (<= 2)][k-chunk][row]
        let pstride = n_kc * rows * 4;
        let part = self.scratch("ptq_part", 2 * pstride)?;
        let pp = self.ptr(part.into(), 2 * pstride)?;
        let skip = self.mv_tune.skip;
        // one launch covers every column: its partial sums can be handed on
        let defer = defer && skip == 0 && (n_tok == 1 || (n_tok == 2 && self.opts.matvec2));
        let seg_rows = [r0, r1 - r0, rows - r1];
        let mut t = 0;
        // columns two at a time: the weights are read once for both
        let plan2 = self.plan_matvec2(rows, bpr);
        while self.opts.matvec2 && t + 2 <= n_tok {
            if !self.mv2_smem_set {
                // 63 KiB of tables: above the 48 KiB default, needs the opt-in
                self.set_max_smem("ptq_matvec2", MV2_SMEM)?;
                self.mv2_smem_set = true;
            }
            if skip != 1 {
                self.launch(
                    "ptq_matvec2",
                    (n_kc as u32, rows.div_ceil((plan2.threads * plan2.nj) as usize) as u32),
                    plan2.threads,
                    MV2_SMEM,
                    &[
                        Arg::Ptr(pw),
                        Arg::Ptr(px + (t * cols * 4) as u64),
                        Arg::Ptr(pp),
                        Arg::U32(rows as u32),
                        Arg::U32(bpr as u32),
                        Arg::Ptr(row_stride),
                        Arg::Ptr(blk_stride),
                        Arg::U32(plan2.kc),
                        Arg::U32(plan2.nj),
                        Arg::Ptr((cols * 4) as u64),
                        Arg::Ptr(pstride as u64),
                    ],
                )?;
            }
            if skip != 2 && !defer {
                self.launch(
                    "ptq_reduce_n",
                    (rows.div_ceil(256) as u32, 2),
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
            }
            t += 2;
        }
        for t in t..n_tok {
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
            if skip != 2 && !defer {
                self.launch_1d(
                    "ptq_reduce",
                    rows,
                    256,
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
                    ],
                )?;
            }
        }
        Ok(defer.then_some(super::fuse::Parts { part: pp, stride: pstride, chunks: n_kc }))
    }

    /// Tensor-core path: activations to saturated f16, then `ptq_mma` over a
    /// (row tile) x (token tile) grid.
    #[allow(clippy::too_many_arguments)]
    fn linear_mma(&mut self, pw: u64, px: u64, py: [u64; 3], seg: (usize, usize), rows: usize, bpr: usize, row_stride: u64, blk_stride: u64, n_tok: usize) -> Result<()> {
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
                Arg::Ptr(py[0]),
                Arg::U32(rows as u32),
                Arg::U32(bpr as u32),
                Arg::Ptr(row_stride),
                Arg::Ptr(blk_stride),
                Arg::U32(n_tok as u32),
                Arg::U32(nfrag as u32),
                Arg::Ptr(py[1]),
                Arg::Ptr(py[2]),
                Arg::U32(seg.0 as u32),
                Arg::U32(seg.1 as u32),
            ],
        )
    }
}
