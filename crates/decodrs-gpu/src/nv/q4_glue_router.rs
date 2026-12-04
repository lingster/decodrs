//! [`crate::q4::Qwen4Ops::q4_router`] on the NVIDIA backend, host side:
//! the logits `W x` and the shared-expert logit in one launch
//! ([`Dense2`], `kernels/inkg_dot.inc` order, the variant by row count), then `q4g_topk` (`kernels/q4g_router.ptx`):
//! softmax, top-k, weights and the shared gate, a warp per row. Ids stay on
//! the device as u32.
//!
//! # Accuracy against `CpuBackend`
//!
//! * Logits: f32 fma chains and butterflies where the cpu sums in f64:
//!   |error| <~ 1e-6 relative to sum |w x|.
//! * `exp` is `ex2.approx` of `(l - max) log2 e` (relative error about
//!   2 ulp + 6e-8 |l - max|); the softmax denominator is summed per lane
//!   then by butterfly (the cpu: sequentially in f32).
//! * The selection is by `p` with ties (equal bits) to the lower id as on
//!   the cpu, so the id SET differs from the cpu's only where two scores are
//!   within those errors of each other (see `tests/q4_glue_router.rs`).
//! * Weights follow the cpu's formula and order (the picks' sum in pick
//!   order, `max(sum, 2^-14)`, one division).

use super::ink_glue::NSL;
use super::{Arg, NvBackend};
use super::q4_glue_dense::Dense2;
use crate::q4::Q4Router;
use crate::{DType, Error, Result, View};

/// Experts a lane holds x 32 (`NM` in the kernel).
const NE_MAX: usize = 512;
/// Rows per `q4g_topk` CTA (a warp each).
const TOPK_ROWS: usize = 4;

/// `DECODRS_Q4_ROUTER1=0`: the two-launch router at 1 and 2 rows too.
fn one_launch() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DECODRS_Q4_ROUTER1").map(|v| v != "0").unwrap_or(true))
}

impl NvBackend {
    pub(crate) fn q4_router_impl(&mut self, a: &Q4Router) -> Result<()> {
        let (r, ne, k, cols) = (a.n_rows, a.n_exp, a.k, a.cols);
        if k == 0 || k > ne || k > 32 || ne > NE_MAX {
            return Err(Error::Shape(format!("q4_router: top {k} of {ne} (device: k <= 32, n_exp <= {NE_MAX})")));
        }
        if a.dtype == DType::F16 {
            return Err(Error::Shape("q4_router: F16 weights (the device takes BF16, F32)".into()));
        }
        if r == 0 {
            return Ok(());
        }
        let lg: View = self.scratch("q4g_lg", r * ne * 4)?.into();
        let sl: View = self.scratch("q4g_sl", r * 4)?.into();
        let (sz, al) = if a.dtype == DType::BF16 { (2, 8) } else { (4, 16) };
        let (pw, ps) = (self.ptr(a.w, ne * cols * sz)?, self.ptr(a.shared, cols * sz)?);
        if pw % al != 0 || ps % al != 0 || cols % 4 != 0 {
            return Err(Error::Shape(format!("q4_router: weights {al}-byte aligned, cols {cols} a multiple of 4")));
        }
        let px = self.ptr_f32x4(a.x, r * cols, "q4_router")?;
        let (plg, psl) = (self.ptr_f32(lg, r * ne)?, self.ptr_f32(sl, r)?);
        let (pids, pwts, psg) = (self.ptr_f32(a.ids, r * k)?, self.ptr_f32(a.wts, r * k)?, self.ptr_f32(a.sgate, r)?);
        if r <= 2 && one_launch() {
            // q4g_router1: q4g_down_s's products and the selection by the
            // last CTA, one launch (one row tile of 2 rows)
            let pc = self.zeroed_scratch("q4g_router1_cnt", 4)?;
            let args = [
                Arg::U32(r as u32),
                Arg::U32(cols as u32),
                Arg::U32(ne as u32),
                Arg::U32((ne + 1) as u32),
                Arg::Ptr(pw),
                Arg::Ptr(ps),
                Arg::U32((a.dtype == DType::BF16) as u32),
                Arg::Ptr(px),
                Arg::Ptr(plg),
                Arg::Ptr(psl),
                Arg::F32(1.0),
                Arg::U32(1),
                Arg::U32(k as u32),
                Arg::Ptr(pids),
                Arg::Ptr(pwts),
                Arg::Ptr(psg),
                Arg::Ptr(pc),
            ];
            return self.launch("q4g_router1", ((ne + 1) as u32, 1), (NSL * 32) as u32, 0, &args);
        }
        self.q4_dense2(&Dense2 { r, k: cols, rank: ne, nout: ne + 1, pd: pw, pi: ps, bf: a.dtype == DType::BF16, px, plo: plg, pinj: psl, inv: 1.0, raw: true })?;
        let args = [
            Arg::U32(r as u32),
            Arg::U32(ne as u32),
            Arg::U32(k as u32),
            Arg::Ptr(self.ptr_f32(lg, r * ne)?),
            Arg::Ptr(self.ptr_f32(sl, r)?),
            Arg::Ptr(pids),
            Arg::Ptr(pwts),
            Arg::Ptr(psg),
        ];
        self.launch("q4g_topk", (r.div_ceil(TOPK_ROWS) as u32, 1), (TOPK_ROWS * 32) as u32, 0, &args)
    }
}
