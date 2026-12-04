//! The glue ops of the mixer on quantized projections ([`crate::q4::Q4MixQ`],
//! Qwen4-35B-A3B) on the NVIDIA backend, host side; the products between
//! them are `linear_q`.
//!
//! * `q4_hc_pre`: `q4g_mix_pre` (`kernels/q4g_mix.ptx`), the Flash-Next
//!   mixer's own pre kernel with the same arguments: the combine and the
//!   grouped norm give the same bits as `q4_mix`'s (one CTA per row).
//! * `q4_hc_lo`: `q4g_hc_lo` (`kernels/q4g_hc.ptx`), the down epilogue's
//!   arithmetic, one thread per element.
//! * `q4_hc_post`: `q4g_hc_post`, the up kernels' gate and mean stage, one
//!   thread per (row, channel).
//!
//! Accuracy against `CpuBackend`: as `q4_mix`'s glue (`q4_glue.rs`): the
//! norm's squares in f32 (cpu f64), `exp` in sigmoid / silu by
//! `ex2.approx`; everything else is the cpu's operation order.

use super::q4_glue::{check_width, pre_kernel, row_threads};
use super::{Arg, NvBackend};
use crate::q4::{Q4HcLo, Q4HcPost, Q4HcPre};
use crate::{Error, Result};

/// Threads per CTA of the elementwise kernels.
const BLOCK: u32 = 256;

fn grid(n: usize) -> Result<(u32, u32)> {
    let g = n.div_ceil(BLOCK as usize);
    u32::try_from(g).map(|g| (g, 1)).map_err(|_| Error::Shape(format!("q4_hc: {n} elements")))
}

fn count(n: usize, what: &str) -> Result<u32> {
    u32::try_from(n).map_err(|_| Error::Shape(format!("{what}: {n} elements (at most 2^32 - 1)")))
}

impl NvBackend {
    pub(crate) fn q4_hc_pre_nv(&mut self, a: &Q4HcPre) -> Result<()> {
        let (r, n, hc, what) = (a.n_rows, a.n, a.hc, "q4_hc_pre");
        check_width(what, n, hc)?;
        if r == 0 {
            return Ok(());
        }
        let w = hc * n;
        let pres = self.ptr_f32x4(a.res, r * w, what)?;
        let add = self.mix_add_args(a.add.as_ref(), r, n, hc, what)?;
        let pnorm = self.ptr_f32x4(a.norm, w, what)?;
        let pxn = self.ptr_f32x4(a.xn, r * w, what)?;
        let mut args = vec![Arg::U32(n as u32), Arg::Ptr(pres)];
        args.extend(add);
        args.extend([Arg::Ptr(pnorm), Arg::Ptr(pxn), Arg::F32(a.eps)]);
        count(4 * r, what)?;
        let (name, grid) = pre_kernel(r);
        self.launch(name, grid, row_threads(n), 0, &args)
    }

    pub(crate) fn q4_hc_lo_nv(&mut self, a: &Q4HcLo) -> Result<()> {
        let what = "q4_hc_lo";
        if a.hc == 0 {
            return Err(Error::Shape(format!("{what}: 0 streams")));
        }
        let nlo = a.n_rows * a.rank;
        let ninj = if a.inj.is_some() { a.n_rows * a.hc } else { 0 };
        if nlo.max(ninj) == 0 {
            return Ok(());
        }
        let plo = self.ptr_f32(a.lo, nlo)?;
        let pinj = match a.inj {
            Some(v) => self.ptr_f32(v, ninj)?,
            None => 0,
        };
        let inv = 1.0 / a.hc as f32;
        let args = [Arg::U32(count(nlo, what)?), Arg::U32(count(ninj, what)?), Arg::Ptr(plo), Arg::Ptr(pinj), Arg::F32(inv)];
        self.launch("q4g_hc_lo", grid(nlo.max(ninj))?, BLOCK, 0, &args)
    }

    pub(crate) fn q4_hc_post_nv(&mut self, a: &Q4HcPost) -> Result<()> {
        let (r, n, hc, what) = (a.n_rows, a.n, a.hc, "q4_hc_post");
        if hc != 4 || n == 0 {
            return Err(Error::Shape(format!("{what}: {hc} streams of {n} (the device takes 4 streams)")));
        }
        let total = r * n;
        if total == 0 {
            return Ok(());
        }
        // every word index of xn / g (4 r n) fits a u32
        count(4 * total, what)?;
        let pxn = self.ptr_f32(a.xn, 4 * total)?;
        let pg = self.ptr_f32(a.g, 4 * total)?;
        let pcur = self.ptr_f32(a.cur, total)?;
        let inv = 1.0 / hc as f32;
        let args = [Arg::U32(n as u32), Arg::U32(total as u32), Arg::Ptr(pxn), Arg::Ptr(pg), Arg::Ptr(pcur), Arg::F32(inv)];
        self.launch("q4g_hc_post", grid(total)?, BLOCK, 0, &args)
    }
}
