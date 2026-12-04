//! [`crate::q4::Qwen4Ops::q4_mix`] on the NVIDIA backend, host side:
//! three launches per call.
//!
//! 1. `q4g_mix_pre` (`kernels/q4g_mix.ptx`): one CTA per row, the combine
//!    (written back to `res`) and the grouped RMS norm into a scratch
//!    `xn [R][4][n]`;
//! 2. the down + inject products on tensor cores (`q4_glue_tc.rs`): `lo =
//!    silu(down xn / 4)` (f32) and `inj = (inject xn) / 4`;
//! 3. the up projection on tensor cores, the sigmoid gates and the stream
//!    mean into `cur`.
//!
//! The projections follow the tensor-core definition of [`Q4Mix`] (f16
//! operands, f32 mma sums in a fixed order of segments and groups) in every
//! row-count variant, so a row's bits never depend on the row count.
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
//! * The norm's squares are f32 where the cpu sums in f64.
//! * The projections' operands are rounded exactly as the cpu definition
//!   rounds them; the sums are f32 mma (the cpu: f64): |error| <~ 1e-6
//!   relative to sum |w x|.
//! * silu / sigmoid as above. Measured: see `tests/q4_glue_mix.rs`.

use super::q4_glue_tc::{tiled_min, TcDown};
use super::{Arg, NvBackend};
use crate::q4::{Q4Add, Q4Mix, Q4Out};
use crate::{DType, Error, Result, View};

/// Largest rank of the mixer (the tensor-core kernels take any multiple
/// of 32; the bound keeps scratch small).
const RANK_MAX: usize = 512;
/// Widest stream of a one-CTA-per-row kernel (4 channels per thread): 640
/// threads, which their register budgets (<= 80, tests/resources.rs) allow.
pub(super) const N_MAX: usize = 2560;

/// `DECODRS_Q4G_FUSE=0`: the separate pre launch at 1 .. 2 rows too.
fn fuse_pre() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DECODRS_Q4G_FUSE").map(|v| v != "0").unwrap_or(true))
}

/// `DECODRS_Q4G_XH=0`: the tiled down stages f32 xn (rounding it itself)
/// instead of the pre's f16 copy.
fn xn_f16() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DECODRS_Q4G_XH").map(|v| v != "0").unwrap_or(true))
}

/// At <= 8 rows the pre runs a CTA per (row, stream) (`q4g_mix_pre4`, same
/// bits; measured: Flash MoE mixer 1 row 35.7 -> 32.4 us, Qwen4-35B
/// `q4_hc_pre` 7.1 -> 4.4 us). `DECODRS_Q4G_PRE4=0`: a CTA per row.
fn pre4() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DECODRS_Q4G_PRE4").map(|v| v != "0").unwrap_or(true))
}

/// The plain pre kernel (no f16 copy) for `r` rows and its grid.
pub(super) fn pre_kernel(r: usize) -> (&'static str, (u32, u32)) {
    if r <= 8 && pre4() {
        ("q4g_mix_pre4", (4 * r as u32, 1))
    } else {
        ("q4g_mix_pre", (r as u32, 1))
    }
}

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
    /// The combine's arguments of `q4g_mix_pre`: out, wts, k, shared, sgate, inj.
    pub(super) fn mix_add_args(&self, add: Option<&Q4Add>, r: usize, n: usize, hc: usize, what: &str) -> Result<[Arg; 6]> {
        let Some(add) = add else {
            return Ok([Arg::Ptr(0), Arg::Ptr(0), Arg::U32(0), Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(0)]);
        };
        let inj = self.ptr_f32x4(add.inj, r * hc, what)?;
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
        if rank == 0 || rank % 32 != 0 || rank > RANK_MAX || n % 16 != 0 {
            return Err(shape(format!("{what}: rank {rank} (a multiple of 32, at most {RANK_MAX}), width {n} (a multiple of 16)")));
        }
        if a.dtype != DType::BF16 {
            return Err(shape(format!("{what}: {:?} mixer weights (the device takes BF16)", a.dtype)));
        }
        if r == 0 {
            return Ok(());
        }
        let w = hc * n;
        let pres = self.ptr_f32x4(a.res, r * w, what)?;
        let add = self.mix_add_args(a.add.as_ref(), r, n, hc, what)?;
        let pnorm = self.ptr_f32x4(a.norm, w, what)?;
        let pcur = self.ptr_f32(a.cur, r * n)?;
        let pinj = match a.inject {
            Some(_) => self.ptr_f32(a.inj, r * hc)?,
            None => 0,
        };
        let pup = self.ptr(a.up, w * rank * 2)?;
        let pd = self.ptr(a.down, rank * w * 2)?;
        let pi = match a.inject {
            Some(m) => self.ptr(m, hc * w * 2)?,
            None => 0,
        };
        if pup % 16 != 0 || pd % 16 != 0 || pi % 16 != 0 {
            return Err(shape(format!("{what}: weights must be 16-byte aligned")));
        }
        let xn: View = self.scratch("q4g_xn", r * w * 4)?.into();
        let lo: View = self.scratch("q4g_lo", r * rank * 4)?.into();
        let pxn = self.ptr_f32x4(xn, r * w, what)?;
        let nout = rank + if a.inject.is_some() { hc } else { 0 };
        let plo = self.ptr_f32(lo, r * rank)?;
        let inv = 1.0 / hc as f32;
        let mut d = TcDown { r, k: w, rank, nout, pd, pi, px: pxn, plo, pinj, inv, xh: false };
        let mut ij = (0, 0);
        if r <= 2 && n == 2560 && a.add.is_none() && fuse_pre() {
            // the pre kernel inside the down launch (q4g_tcv_downp): only
            // without a combine (measured: with one, each CTA recomputing it
            // costs more than the launch it saves; ledger)
            let ijs: View = self.scratch("q4g_ijs", r * hc * 4)?.into();
            let pijs = self.ptr_f32(ijs, r * hc)?;
            let pre = [Arg::Ptr(pres), add[0], add[1], add[2], add[3], add[4], add[5], Arg::Ptr(pnorm)];
            self.tc_down_fused(&d, pre, a.eps, pxn, pijs)?;
            ij = (pijs, pinj);
        } else {
            let mut args = vec![Arg::U32(n as u32), Arg::Ptr(pres)];
            args.extend(add);
            args.extend([Arg::Ptr(pnorm), Arg::Ptr(pxn), Arg::F32(a.eps)]);
            if r >= tiled_min() && xn_f16() {
                // the pre also writes xn as f16 for the tiled down's staging
                // (two-part definition: its high, then its low parts)
                let parts = if crate::cpu::mix_p1() { 2 } else { 1 };
                let xh: View = self.scratch("q4g_xh", parts * r * w * 2)?.into();
                let pxh = self.ptr(xh, parts * r * w * 2)?;
                args.push(Arg::Ptr(pxh));
                let pre = if parts == 2 { "q4g_mix_pre_h2" } else { "q4g_mix_pre_h" };
                self.launch(pre, (r as u32, 1), row_threads(n), 0, &args)?;
                (d.px, d.xh) = (pxh, true);
            } else {
                let (name, grid) = pre_kernel(r);
                self.launch(name, grid, row_threads(n), 0, &args)?;
            }
            self.tc_down(&d)?;
        }
        if let Some(i) = self.q4_dump_slot(r) {
            self.q4_dump(i, r, "xn", xn, r * w)?;
            self.q4_dump(i, r, "lo", lo, r * rank)?;
        }
        self.tc_up(n, rank, r, plo, pup, pxn, pcur, inv, ij)
    }
}
