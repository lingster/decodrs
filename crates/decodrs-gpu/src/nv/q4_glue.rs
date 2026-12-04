//! [`crate::q4::Qwen4Ops::q4_mix`] on the NVIDIA backend, host side:
//! three launches per call.
//!
//! 1. `q4g_mix_pre` (`kernels/q4g_mix.ptx`): one CTA per row, the combine
//!    (written back to `res`) and the grouped RMS norm into a scratch
//!    `xn [R][4][n]`;
//! 2. `q4g_down*` (`kernels/q4g_down.ptx`, `q4g_down_w.ptx`): `lo =
//!    silu(down xn / 4)` and `inj = (inject xn) / 4`, summed in
//!    `kernels/inkg_dot.inc`'s order in every variant (1 row: a CTA of 8
//!    slice warps per output; 2 .. 32 rows: the same with 4 outputs x 2 or 4
//!    rows per warp; more: `q4g_down_t`, tiles of 16 rows x 32 outputs
//!    through shared memory, lane l still lane l of the order);
//! 3. `q4g_mix_up*` (`kernels/q4g_mix_up.ptx`, one row; `q4g_mix_upr.ptx`,
//!    more: a warp per channel keeps its weights in registers and walks
//!    every row tile): the up projection (the same order over `rank`), the
//!    sigmoid gates and the stream mean into `cur`.
//!
//! No upload or allocation per call beyond scratch that grows on demand;
//! nothing is device-global, so each card of a two-card backend runs it on
//! its own context. A row's result never depends on the other rows of the
//! call (every sum has a fixed order per row, see the kernel files).
//!
//! # Accuracy against `CpuBackend`
//!
//! * The combine is the cpu's arithmetic (mul then add, slots in order)
//!   except `2 sigmoid(inj)`, whose `exp` is `ex2.approx` (relative error of
//!   the sigmoid <= 2e-7 + 6e-8 |x|, `kernels/inkg_math.inc`).
//! * Sums of squares and dots are f32 (fma chains, butterflies) where the
//!   cpu accumulates in f64: |error| <~ 1e-6 relative to sum |w x|.
//! * silu / sigmoid as above. Measured: see `tests/q4_glue_mix.rs`.

use super::ink_glue::{variant, Variant, NSL};
use super::{Arg, NvBackend};
use crate::q4::{Q4Mix, Q4Out};
use crate::{DType, Error, Result, View};

/// Rows per tile and channels (warps) per CTA of `q4g_mix_up` (`RT`, `WPC`).
const UP_RT: usize = 8;
const UP_WPC: usize = 8;
/// Largest rank `q4g_mix_up` holds in shared memory (`RMAX`).
const RANK_MAX: usize = 512;
/// Widest stream of a one-CTA-per-row kernel (4 channels per thread): 640
/// threads, which their register budgets (<= 80, tests/resources.rs) allow.
pub(super) const N_MAX: usize = 2560;

fn shape(msg: String) -> Error {
    Error::Shape(msg)
}

/// Threads of a one-CTA-per-row kernel over `n` channels (4 per thread).
pub(super) fn row_threads(n: usize) -> u32 {
    (n / 4).div_ceil(32) as u32 * 32
}

/// The stream width rules of the one-CTA-per-row kernels.
pub(super) fn check_width(what: &str, n: usize, hc: usize) -> Result<()> {
    if hc != 4 {
        return Err(shape(format!("{what}: {hc} streams (the device kernels take 4)")));
    }
    if n == 0 || n % 4 != 0 || n > N_MAX {
        return Err(shape(format!("{what}: width {n} (a multiple of 4, at most {N_MAX})")));
    }
    Ok(())
}

impl NvBackend {
    /// `lo = silu(down xn / hc)` and `inj = (inject xn) / hc` in one launch
    /// (`kernels/q4g_down.ptx`, the dense kernels' order and row tiling).
    fn mix_down(&mut self, a: &Q4Mix, pxn: u64, lo: View, pinj: u64) -> Result<()> {
        let (r, w, rank, what) = (a.n_rows, a.hc * a.n, a.rank, "q4_mix");
        let (sz, al) = if a.dtype == DType::BF16 { (2, 8) } else { (4, 16) };
        let pd = self.ptr(a.down, rank * w * sz)?;
        let pi = match a.inject {
            Some(m) => self.ptr(m, a.hc * w * sz)?,
            None => 0,
        };
        if pd % al != 0 || pi % al != 0 {
            return Err(shape(format!("{what}: down / inject weights must be {al}-byte aligned")));
        }
        let nout = rank + if a.inject.is_some() { a.hc } else { 0 };
        // measured (ledger): small up to 1 row, blocked 2 .. 32 (activation
        // reuse), then the big variant
        let v = match r {
            1 => variant("q4g_down", "q4g_down_s", 1, NSL, 4),
            2 => Variant { name: "q4g_down_w2", rt: 2, per_cta: 4, threads: (NSL * 32) as u32 },
            3..=32 => Variant { name: "q4g_down_w4", rt: 4, per_cta: 4, threads: (NSL * 32) as u32 },
            _ => variant("q4g_down", "q4g_down_s", usize::MAX, NSL, 4),
        };
        let args = [
            Arg::U32(r as u32),
            Arg::U32(w as u32),
            Arg::U32(rank as u32),
            Arg::U32(nout as u32),
            Arg::Ptr(pd),
            Arg::Ptr(pi),
            Arg::U32((a.dtype == DType::BF16) as u32),
            Arg::Ptr(pxn),
            Arg::Ptr(self.ptr_f32(lo, r * rank)?),
            Arg::Ptr(pinj),
            Arg::F32(1.0 / a.hc as f32),
        ];
        if r > 32 && w % 8 == 0 && pd % 16 == 0 && pi % 16 == 0 {
            // tiled: 16 rows x 32 outputs per CTA (kernels/q4g_down_t.ptx)
            let mut targs: Vec<Arg> = args.to_vec();
            targs.remove(6);
            let name = if a.dtype == DType::BF16 { "q4g_down_t" } else { "q4g_down_t_f" };
            return self.launch(name, (nout.div_ceil(32) as u32, r.div_ceil(16) as u32), 512, 0, &targs);
        }
        self.launch(v.name, (nout.div_ceil(v.per_cta) as u32, r.div_ceil(v.rt) as u32), v.threads, 0, &args)
    }

    /// The combine's arguments of `q4g_mix_pre`: out, wts, k, shared, sgate, inj.
    fn mix_add_args(&self, a: &Q4Mix) -> Result<[Arg; 6]> {
        let (r, n, what) = (a.n_rows, a.n, "q4_mix");
        let Some(add) = &a.add else {
            return Ok([Arg::Ptr(0), Arg::Ptr(0), Arg::U32(0), Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(0)]);
        };
        let inj = self.ptr_f32x4(add.inj, r * a.hc, what)?;
        Ok(match add.out {
            Q4Out::Plain(v) => [Arg::Ptr(self.ptr_f32x4(v, r * n, what)?), Arg::Ptr(0), Arg::U32(0), Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(inj)],
            Q4Out::Moe { src, wts, k, shared, sgate } => {
                if k == 0 {
                    return Err(shape(format!("{what}: MoE sum of 0 slots")));
                }
                [
                    Arg::Ptr(self.ptr_f32x4(src, r * k * n, what)?),
                    Arg::Ptr(self.ptr_f32(wts, r * k)?),
                    Arg::U32(k as u32),
                    Arg::Ptr(self.ptr_f32x4(shared, r * n, what)?),
                    Arg::Ptr(self.ptr_f32(sgate, r)?),
                    Arg::Ptr(inj),
                ]
            }
        })
    }

    pub(crate) fn q4_mix_impl(&mut self, a: &Q4Mix) -> Result<()> {
        let (r, n, hc, rank, what) = (a.n_rows, a.n, a.hc, a.rank, "q4_mix");
        check_width(what, n, hc)?;
        if rank == 0 || rank % 4 != 0 || rank > RANK_MAX {
            return Err(shape(format!("{what}: rank {rank} (a multiple of 4, at most {RANK_MAX})")));
        }
        let bf = match a.dtype {
            DType::BF16 => true,
            DType::F32 => false,
            DType::F16 => return Err(shape(format!("{what}: F16 mixer weights (the device takes BF16, F32)"))),
        };
        if r == 0 {
            return Ok(());
        }
        let w = hc * n;
        let pres = self.ptr_f32x4(a.res, r * w, what)?;
        let add = self.mix_add_args(a)?;
        let pnorm = self.ptr_f32x4(a.norm, w, what)?;
        let pcur = self.ptr_f32(a.cur, r * n)?;
        let pinj = match a.inject {
            Some(_) => self.ptr_f32(a.inj, r * hc)?,
            None => 0,
        };
        let pup = self.ptr(a.up, w * rank * if bf { 2 } else { 4 })?;
        if pup % 16 != 0 {
            return Err(shape(format!("{what}: up weights must be 16-byte aligned")));
        }
        let xn: View = self.scratch("q4g_xn", r * w * 4)?.into();
        let lo: View = self.scratch("q4g_lo", r * rank * 4)?.into();
        let pxn = self.ptr_f32x4(xn, r * w, what)?;
        let mut args = vec![Arg::U32(n as u32), Arg::Ptr(pres)];
        args.extend(add);
        args.extend([Arg::Ptr(pnorm), Arg::Ptr(pxn), Arg::F32(a.eps)]);
        self.launch("q4g_mix_pre", (r as u32, 1), row_threads(n), 0, &args)?;
        self.mix_down(a, pxn, lo, pinj)?;
        let plo = self.ptr_f32(lo, r * rank)?;
        let inv = 1.0 / hc as f32;
        let args = [
            Arg::U32(n as u32),
            Arg::U32(rank as u32),
            Arg::U32(r as u32),
            Arg::Ptr(plo),
            Arg::Ptr(pup),
            Arg::Ptr(pxn),
            Arg::Ptr(pcur),
            Arg::F32(inv),
        ];
        let (name, tiles) = match (r, bf) {
            (1, true) => ("q4g_mix_up_1", 1),
            (1, false) => ("q4g_mix_up_1f", 1),
            (_, true) if r >= 2 => ("q4g_mix_upr", 1),
            (_, false) if r >= 2 => ("q4g_mix_upr_f", 1),
            (_, true) => ("q4g_mix_up", r.div_ceil(UP_RT)),
            (_, false) => ("q4g_mix_up_f", r.div_ceil(UP_RT)),
        };
        self.launch(name, (n.div_ceil(UP_WPC) as u32, tiles as u32), (UP_WPC * 32) as u32, 0, &args)
    }
}
