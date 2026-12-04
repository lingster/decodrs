//! [`crate::q4::Qwen4Ops::q4_router`] on the NVIDIA backend, host side:
//! the logits `W x` and the shared-expert logit in one `inkg_dense` launch
//! (`kernels/inkg_dot.inc` order), then `q4g_topk` (`kernels/q4g_router.ptx`):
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

use super::{Arg, NvBackend};
use crate::ink::InkDense;
use crate::q4::Q4Router;
use crate::{DType, Error, Result, View};

/// Experts a lane holds x 32 (`NM` in the kernel).
const NE_MAX: usize = 512;
/// Rows per `q4g_topk` CTA (a warp each).
const TOPK_ROWS: usize = 4;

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
        let dense = [
            InkDense { w: a.w, dtype: a.dtype, rows: ne, cols, x: a.x, y: lg },
            InkDense { w: a.shared, dtype: a.dtype, rows: 1, cols, x: a.x, y: sl },
        ];
        self.ink_linear_small_impl(&dense, r)?;
        let args = [
            Arg::U32(r as u32),
            Arg::U32(ne as u32),
            Arg::U32(k as u32),
            Arg::Ptr(self.ptr_f32(lg, r * ne)?),
            Arg::Ptr(self.ptr_f32(sl, r)?),
            Arg::Ptr(self.ptr_f32(a.ids, r * k)?),
            Arg::Ptr(self.ptr_f32(a.wts, r * k)?),
            Arg::Ptr(self.ptr_f32(a.sgate, r)?),
        ];
        self.launch("q4g_topk", (r.div_ceil(TOPK_ROWS) as u32, 1), (TOPK_ROWS * 32) as u32, 0, &args)
    }
}
