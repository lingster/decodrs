//! [`crate::ink::InklingOps`] glue on the NVIDIA backend: the depth mix
//! (`kernels/inkg_mix.ptx`, one launch) and the loop controller
//! (`kernels/inkg_ctrl.ptx`: `inkg_ctrl_down`, then `inkg_ctrl_up` with the
//! post norm done by the last CTA of each row tile; two launches for up to
//! three controllers of one call).
//!
//! Accuracy against `CpuBackend`: the CPU sums squares, dots and the softmax
//! denominator in f64, the device in f32 (fma chains, warp butterflies, the
//! warps' partials in warp order), and `exp` / `tanh` are the
//! `inkg_math.inc` approximations; observed differences are a few 1e-7
//! relative (see `tests/ink_glue.rs`).

use super::ink_glue::{small_rows, variant, wide, Variant, NSL};
use super::{Arg, NvBackend};
use crate::ink::{InkControl, InkMix, MIX_MAX_STATES};
use crate::{Error, Result};

/// Controllers per launch (`CMAX` in kernels/inkg_ctrl.ptx).
const CTRL_MAX: usize = 3;
/// Queries per mix call the kernel holds.
const MIX_MAX_Q: usize = 4;
/// Widest row a CTA of `inkg_mix` takes (4 elements per thread; at 85
/// registers a CTA may have 640 threads).
const ROW_MAX: usize = 2560;

fn shape(msg: String) -> Error {
    Error::Shape(msg)
}

/// Threads of a one-CTA-per-row kernel over `n` elements (4 per thread).
fn row_threads(n: usize) -> u32 {
    (n / 4).div_ceil(32) as u32 * 32
}

impl NvBackend {
    pub(crate) fn ink_mix_impl(&mut self, a: &InkMix) -> Result<()> {
        if a.states.is_empty() || a.states.len() > MIX_MAX_STATES {
            return Err(shape(format!("ink_mix: {} states", a.states.len())));
        }
        if a.n_q == 0 || a.n_q > MIX_MAX_Q || a.post.is_some_and(|p| p.len() != a.n_q) {
            return Err(shape(format!("ink_mix: {} queries (1..=4, one post weight each)", a.n_q)));
        }
        if a.n % 4 != 0 || a.n == 0 || a.n > ROW_MAX {
            return Err(shape(format!("ink_mix: width {} (a multiple of 4, at most {ROW_MAX})", a.n)));
        }
        if a.n_rows == 0 {
            return Ok(());
        }
        let n = a.n;
        let mut args = vec![Arg::U32(n as u32), Arg::U32(a.states.len() as u32)];
        for i in 0..MIX_MAX_STATES {
            args.push(Arg::Ptr(match a.states.get(i) {
                Some(&s) => self.ptr_f32x4(s, a.n_rows * n, "ink_mix")?,
                None => 0,
            }));
        }
        args.push(Arg::Ptr(self.ptr_f32x4(a.query, a.n_q * n, "ink_mix")?));
        args.push(Arg::U32(a.n_q as u32));
        args.push(Arg::Ptr(self.ptr_f32x4(a.out, a.n_rows * a.n_q * n, "ink_mix")?));
        args.push(Arg::F32(a.eps));
        for q in 0..MIX_MAX_Q {
            args.push(Arg::Ptr(match a.post.and_then(|p| p.get(q)) {
                Some(&w) => self.ptr_f32x4(w, n, "ink_mix")?,
                None => 0,
            }));
        }
        args.push(Arg::F32(a.post_eps));
        // 1 / n and the softmax scale 1 / sqrt(n) as the CPU rounds them
        args.extend([Arg::F32(1.0 / n as f32), Arg::F32(1.0 / (n as f32).sqrt())]);
        self.launch("inkg_mix", (a.n_rows as u32, 1), row_threads(n), 0, &args)
    }

    /// Controllers in launches of up to `CTRL_MAX` that share `n`, `rank`,
    /// the eps values and the row count (two launches per group).
    pub(crate) fn ink_control_impl(&mut self, a: &[InkControl]) -> Result<()> {
        let same = |x: &InkControl, y: &InkControl| (x.n, x.rank, x.n_rows, x.eps.to_bits(), x.post_eps.to_bits()) == (y.n, y.rank, y.n_rows, y.eps.to_bits(), y.post_eps.to_bits());
        let mut i = 0;
        while i < a.len() {
            let mut k = 1;
            while i + k < a.len() && k < CTRL_MAX && same(&a[i], &a[i + k]) {
                k += 1;
            }
            self.control_group(&a[i..i + k])?;
            i += k;
        }
        Ok(())
    }

    /// The pointers of one controller: cur, msg, down, gain, forget, out,
    /// post (0: none), strides (cur | msg << 32).
    fn control_ptrs(&self, a: &InkControl) -> Result<[u64; 8]> {
        let (n, rank, r) = (a.n, a.rank, a.n_rows);
        if n % 4 != 0 || n == 0 || n > ROW_MAX || rank % 4 != 0 || rank == 0 || rank > 128 {
            return Err(shape(format!("ink_control: n {n} (multiple of 4, <= {ROW_MAX}), rank {rank} (multiple of 4, <= 128)")));
        }
        if a.cur_stride % 4 != 0 || a.msg_stride % 4 != 0 || a.cur_stride < n || a.msg_stride < n {
            return Err(shape("ink_control: row strides must be multiples of 4 and >= n".into()));
        }
        let what = "ink_control";
        Ok([
            self.ptr_f32x4(a.cur, (r - 1) * a.cur_stride + n, what)?,
            self.ptr_f32x4(a.msg, (r - 1) * a.msg_stride + n, what)?,
            self.ptr_f32x4(a.down, rank * 2 * n, what)?,
            self.ptr_f32x4(a.gain, n * rank, what)?,
            self.ptr_f32x4(a.forget, n * rank, what)?,
            self.ptr_f32x4(a.out, r * n, what)?,
            match a.post {
                Some(w) => self.ptr_f32(w, n)?,
                None => 0,
            },
            a.cur_stride as u64 | (a.msg_stride as u64) << 32,
        ])
    }

    fn control_group(&mut self, cs: &[InkControl]) -> Result<()> {
        let a = &cs[0];
        let (n, rank, r, nc) = (a.n, a.rank, a.n_rows, cs.len());
        if r == 0 {
            return Ok(());
        }
        let ps: Vec<[u64; 8]> = cs.iter().map(|c| self.control_ptrs(c)).collect::<Result<_>>()?;
        let g = self.scratch("inkg_ctrl_g", nc * r * rank * 4)?;
        let pgs = self.ptr(g.into(), nc * r * rank * 4)?;
        // down: small = a CTA of 2 NSL warps per output (both halves' slices)
        let mut v = variant("inkg_ctrl_down", "inkg_ctrl_down_s", r, 2 * NSL, 4);
        if v.per_cta > 1 && wide() {
            // wide: 8 warps x 4 outputs x 8 rows per CTA
            v = Variant { name: "inkg_ctrl_down_w", rt: 8, per_cta: 32, threads: 256 };
        }
        let bpc = rank.div_ceil(v.per_cta);
        let mut args = vec![Arg::U32(n as u32), Arg::U32(rank as u32), Arg::F32(a.eps), Arg::U32(r as u32), Arg::Ptr(pgs), Arg::U32(bpc as u32)];
        for j in 0..CTRL_MAX {
            let p = ps.get(j).copied().unwrap_or([0; 8]);
            args.extend([Arg::Ptr(p[0]), Arg::Ptr(p[1]), Arg::Ptr(p[2]), Arg::Ptr(p[7])]);
        }
        self.launch(v.name, ((nc * bpc) as u32, r.div_ceil(v.rt) as u32), v.threads, 0, &args)?;
        // up + post norm: partial sums per (controller, row, CTA), one arrival
        // count per (controller, row tile); 32 channels per CTA
        let nb = n.div_ceil(32);
        let part = self.scratch("inkg_ctrl_part", nc * r * nb * 4)?;
        let pp = self.ptr(part.into(), nc * r * nb * 4)?;
        let (up, rt) = if r <= small_rows() { ("inkg_ctrl_up_s", 2) } else { ("inkg_ctrl_up", 8) };
        let tiles = r.div_ceil(rt);
        let pn = self.zeroed_scratch("inkg_ctrl_cnt", nc * tiles * 4)?;
        let mut args = vec![Arg::U32(n as u32), Arg::U32(rank as u32), Arg::F32(a.post_eps), Arg::U32(r as u32), Arg::Ptr(pgs), Arg::Ptr(pp), Arg::Ptr(pn), Arg::U32(nb as u32)];
        for j in 0..CTRL_MAX {
            let p = ps.get(j).copied().unwrap_or([0; 8]);
            args.extend([Arg::Ptr(p[0]), Arg::Ptr(p[1]), Arg::Ptr(p[3]), Arg::Ptr(p[4]), Arg::Ptr(p[5]), Arg::Ptr(p[6]), Arg::Ptr(p[7])]);
        }
        self.launch(up, ((nc * nb) as u32, tiles as u32), 128, 0, &args)
    }
}
