//! [`crate::ink::InklingOps`] glue on the NVIDIA backend, host side:
//! soft-cap, `situ`, the small dense products and the router
//! (`kernels/inkg_elem.ptx`, `inkg_dense.ptx`, `inkg_router.ptx`). Mix and controller
//! are in `ink_glue_mix.rs`, the conv in `ink_glue_conv.rs`.
//!
//! Every launch takes its pointers and sizes as parameters: no upload and
//! no allocation per call (the router's scratch grows on demand and is
//! reused). A row's result never depends on the other rows of the call
//! (fixed summation order per row, see the kernel files).
//!
//! # Accuracy against `CpuBackend`
//!
//! * `ink_situ`, `ink_softcap`: `tanh` and `sigmoid` as in
//!   `kernels/inkg_math.inc` (relative error <= 2.5e-7, and <= 2e-7 +
//!   6e-8 |x| for the sigmoid); everything else rounds like the CPU.
//! * `ink_linear_small`, the router's logits: f32 fma chains + a warp
//!   butterfly where the CPU accumulates in f64: |error| <~ 1e-5 sum |w x|.
//! * `ink_router`: ids equal the CPU's except where two scores are within
//!   that error of each other; ties (equal bits) go to the lower id as on
//!   the CPU; weights follow the CPU's formula in its order.

use super::{Arg, NvBackend};
use crate::ink::{InkDense, InkRouter};
use crate::{DType, Error, Result, View};

/// The two shapes of the dense kernels (`kernels/inkg_dot.inc`), which give
/// the same bits: `big` (a warp per output, tiles of 8 rows, 4 warps per
/// CTA) and `small` (a CTA of `NSL` warps per output, one slice each, tiles
/// of 2 rows) for latency at few rows.
#[derive(Clone, Copy)]
pub(super) struct Variant {
    pub name: &'static str,
    /// rows per tile
    pub rt: usize,
    /// outputs per CTA (0: one CTA per output)
    pub per_cta: usize,
    pub threads: u32,
}

/// Slices of a dot (`NSL` in the kernels): warps per output of `small`.
pub(super) const NSL: usize = 8;
/// Products per `inkg_dense` launch.
const DENSE_MAX: usize = 5;

/// Up to this many rows the small variants run (`DECODRS_INK_SMALL_ROWS`).
pub(super) fn small_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DECODRS_INK_SMALL_ROWS").ok().and_then(|s| s.parse().ok()).unwrap_or(16))
}

/// Above `small_rows` the router and the controller's down projection run
/// their wide variants (`kernels/inkg_dot2.inc`; `DECODRS_INK_WIDE=0`: the
/// big ones, for measurements). Same bits.
pub(super) fn wide() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DECODRS_INK_WIDE").map(|v| v != "0").unwrap_or(true))
}

/// `base` or `base_s` for `n_rows` rows: `warps_small` warps per CTA (one
/// output) or `warps_big` (one output each, `WPC` in the kernel).
pub(super) fn variant(base: &'static str, small: &'static str, n_rows: usize, warps_small: usize, warps_big: usize) -> Variant {
    if n_rows <= small_rows() {
        Variant { name: small, rt: 2, per_cta: 1, threads: (warps_small * 32) as u32 }
    } else {
        Variant { name: base, rt: 8, per_cta: warps_big, threads: (warps_big * 32) as u32 }
    }
}

fn shape(msg: String) -> Error {
    Error::Shape(msg)
}

impl NvBackend {
    /// Pointer to `n` f32 at a 16-byte aligned view (vector loads).
    pub(super) fn ptr_f32x4(&self, v: View, n: usize, what: &str) -> Result<u64> {
        let p = self.ptr_f32(v, n)?;
        if p % 16 != 0 {
            return Err(shape(format!("{what}: view must be 16-byte aligned")));
        }
        Ok(p)
    }

    /// Scratch that starts zeroed whenever it is (re)allocated.
    pub(super) fn zeroed_scratch(&mut self, name: &'static str, bytes: usize) -> Result<u64> {
        let fresh = match self.scratch.get(name) {
            Some(b) => self.dev(*b)?.size < bytes,
            None => true,
        };
        let b = self.scratch(name, bytes)?;
        let p = self.ptr(b.into(), bytes)?;
        if fresh {
            let size = self.dev(b)?.size;
            super::cu!(self, (self.cu.memset_d8_async)(p, 0, size, std::ptr::null_mut()));
        }
        Ok(p)
    }

    pub(crate) fn ink_softcap_impl(&mut self, x: View, x_stride: usize, y: View, n_rows: usize, n: usize, cap: f32) -> Result<()> {
        let total = n_rows * n;
        if total == 0 {
            return Ok(());
        }
        if x_stride < n || total > u32::MAX as usize {
            return Err(shape(format!("ink_softcap: stride {x_stride} < {n}")));
        }
        let px = self.ptr_f32(x, (n_rows - 1) * x_stride + n)?;
        let py = self.ptr_f32(y, total)?;
        let args = [Arg::Ptr(px), Arg::U32(x_stride as u32), Arg::Ptr(py), Arg::U32(n as u32), Arg::U32(total as u32), Arg::F32(cap), Arg::F32(1.0 / cap)];
        self.launch_1d("inkg_softcap", total, 256, &args)
    }

    /// Test only: leave NaN in the registers of every SM
    /// (`kernels/inkg_poison.ptx`), so that a kernel reading a register it
    /// never wrote fails loudly in the next launch instead of rarely.
    pub fn poison_registers_for_tests(&mut self) -> Result<()> {
        let b = self.scratch("inkg_poison", 4 * 128)?;
        let p = self.ptr(b.into(), 4 * 128)?;
        let nan: Vec<u8> = (0..128).flat_map(|_| f32::NAN.to_le_bytes()).collect();
        self.upload_impl(b.into(), &nan)?;
        let blocks = self.info.sm_count * 8;
        for threads in [32u32, 128, 576, 1024] {
            self.launch("inkg_poison", (blocks, 1), threads, 0, &[Arg::Ptr(p), Arg::Ptr(p + 4 * 100)])?;
        }
        Ok(())
    }

    pub(crate) fn ink_situ_impl(&mut self, gu: View, y: View, n: usize, nff: usize, beta: f32, lbeta: f32) -> Result<()> {
        let total = n * nff;
        if total == 0 {
            return Ok(());
        }
        let pg = self.ptr_f32(gu, 2 * total)?;
        let py = self.ptr_f32(y, total)?;
        let args = [Arg::Ptr(pg), Arg::Ptr(py), Arg::U32(nff as u32), Arg::U32(total as u32), Arg::F32(beta), Arg::F32(1.0 / beta), Arg::F32(lbeta), Arg::F32(if lbeta > 0.0 { 1.0 / lbeta } else { 0.0 })];
        self.launch_1d("inkg_situ", total, 256, &args)
    }

    /// Pointer to a dense weight `[rows][cols]` and whether it is BF16.
    fn dense_weight(&self, o: &InkDense) -> Result<(u64, bool)> {
        let what = "ink_linear_small";
        if o.cols % 4 != 0 {
            return Err(shape(format!("{what}: cols {} not a multiple of 4", o.cols)));
        }
        match o.dtype {
            DType::F32 => Ok((self.ptr_f32x4(o.w, o.rows * o.cols, what)?, false)),
            DType::BF16 => {
                let p = self.ptr(o.w, o.rows * o.cols * 2)?;
                if p % 8 != 0 {
                    return Err(shape(format!("{what}: BF16 weight must be 8-byte aligned")));
                }
                Ok((p, true))
            }
            DType::F16 => Err(shape(format!("{what}: F16 weights are not supported (F32, BF16)"))),
        }
    }

    pub(crate) fn ink_linear_small_impl(&mut self, ops: &[InkDense], n_rows: usize) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let v = variant("inkg_dense", "inkg_dense_s", n_rows, NSL, 4);
        for chunk in ops.chunks(DENSE_MAX) {
            let mut args = vec![Arg::U32(n_rows as u32)];
            let mut end = 0usize;
            for j in 0..DENSE_MAX {
                match chunk.get(j) {
                    Some(o) => {
                        let (pw, bf) = self.dense_weight(o)?;
                        let px = self.ptr_f32x4(o.x, n_rows * o.cols, "ink_linear_small")?;
                        let py = self.ptr_f32(o.y, n_rows * o.rows)?;
                        end += o.rows.div_ceil(v.per_cta);
                        args.extend([Arg::Ptr(end as u64 | (o.rows as u64) << 32), Arg::Ptr(pw), Arg::Ptr(px), Arg::Ptr(py), Arg::Ptr(o.cols as u64 | (bf as u64) << 32)]);
                    }
                    None => args.extend([Arg::Ptr(end as u64), Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(0)]),
                }
            }
            self.launch(v.name, (end as u32, n_rows.div_ceil(v.rt) as u32), v.threads, 0, &args)?;
        }
        Ok(())
    }

    pub(crate) fn ink_router_impl(&mut self, a: &InkRouter) -> Result<()> {
        if a.k == 0 || a.k > a.n_exp || a.k > 32 || a.n_exp > 128 {
            return Err(shape(format!("ink_router: top {} of {} (device: k <= 32, n_exp <= 128)", a.k, a.n_exp)));
        }
        if a.cols % 4 != 0 {
            return Err(shape(format!("ink_router: cols {} not a multiple of 4", a.cols)));
        }
        if a.n_rows == 0 {
            return Ok(());
        }
        let px = self.ptr_f32x4(a.x, a.n_rows * a.cols, "ink_router")?;
        let pw = self.ptr_f32x4(a.w, a.n_exp * a.cols, "ink_router")?;
        let pb = match a.bias {
            Some(b) => self.ptr_f32(b, a.n_exp)?,
            None => 0,
        };
        let pi = self.ptr(a.ids, a.n_rows * a.k * 4)?;
        let pt = self.ptr_f32(a.wts, a.n_rows * a.k)?;
        let mut v = variant("inkg_router", "inkg_router_s", a.n_rows, NSL, 4);
        if v.per_cta > 1 && wide() {
            // 4 warps x 4 experts x 4 rows per CTA
            v = Variant { name: "inkg_router_w", rt: 4, per_cta: 16, threads: 128 };
        }
        let tiles = a.n_rows.div_ceil(v.rt);
        let prob = self.scratch("inkg_router_prob", a.n_rows * a.n_exp * 4)?;
        let pp = self.ptr(prob.into(), a.n_rows * a.n_exp * 4)?;
        // one arrival count per row tile; the last CTA resets it
        let pc = self.zeroed_scratch("inkg_router_cnt", tiles * 4)?;
        let args = [
            Arg::Ptr(px),
            Arg::Ptr(pw),
            Arg::Ptr(pb),
            Arg::U32(a.cols as u32),
            Arg::U32(a.n_exp as u32),
            Arg::U32(a.k as u32),
            Arg::F32(a.scale),
            Arg::U32(a.n_rows as u32),
            Arg::Ptr(pp),
            Arg::Ptr(pc),
            Arg::Ptr(pi),
            Arg::Ptr(pt),
        ];
        self.launch(v.name, (a.n_exp.div_ceil(v.per_cta) as u32, tiles as u32), v.threads, 0, &args)
    }
}
