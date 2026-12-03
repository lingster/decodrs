//! [`crate::ink::InklingOps`] glue on the NVIDIA backend: the depth mix
//! (`kernels/inkg_mix.ptx`, one launch) and the loop controller
//! (`kernels/inkg_ctrl.ptx`: `inkg_ctrl_down`, `inkg_ctrl_up`, and
//! `inkg_rownorm` when there is a post norm).
//!
//! Accuracy against `CpuBackend`: the CPU sums squares, dots and the softmax
//! denominator in f64, the device in f32 (fma chains, warp butterflies, the
//! warps' partials in warp order), and `exp` / `tanh` are the
//! `inkg_math.inc` approximations; observed differences are a few 1e-7
//! relative (see `tests/ink_glue.rs`).

use super::ink_glue::{RT, WPC};
use super::{Arg, NvBackend};
use crate::ink::{InkControl, InkMix, MIX_MAX_STATES};
use crate::{Error, Result};

/// Queries per mix call the kernel holds.
const MIX_MAX_Q: usize = 4;
/// Widest row a CTA of `inkg_mix` / `inkg_rownorm` takes (4 per thread).
const ROW_MAX: usize = 4096;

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
        self.launch("inkg_mix", (a.n_rows as u32, 1), row_threads(n), 0, &args)
    }

    pub(crate) fn ink_control_impl(&mut self, a: &InkControl) -> Result<()> {
        let (n, rank) = (a.n, a.rank);
        if n % 4 != 0 || n == 0 || n > ROW_MAX || rank % 4 != 0 || rank == 0 || rank > 128 {
            return Err(shape(format!("ink_control: n {n} (multiple of 4, <= {ROW_MAX}), rank {rank} (multiple of 4, <= 128)")));
        }
        if a.cur_stride % 4 != 0 || a.msg_stride % 4 != 0 || a.cur_stride < n || a.msg_stride < n {
            return Err(shape("ink_control: row strides must be multiples of 4 and >= n".into()));
        }
        if a.n_rows == 0 {
            return Ok(());
        }
        let r = a.n_rows;
        let what = "ink_control";
        let pc = self.ptr_f32x4(a.cur, (r - 1) * a.cur_stride + n, what)?;
        let pm = self.ptr_f32x4(a.msg, (r - 1) * a.msg_stride + n, what)?;
        let pd = self.ptr_f32x4(a.down, rank * 2 * n, what)?;
        let pg = self.ptr_f32x4(a.gain, n * rank, what)?;
        let pf = self.ptr_f32x4(a.forget, n * rank, what)?;
        let po = self.ptr_f32x4(a.out, r * n, what)?;
        let g = self.scratch("inkg_ctrl_g", r * rank * 4)?;
        let pgs = self.ptr(g.into(), r * rank * 4)?;
        let (cs, ms) = (Arg::U32(a.cur_stride as u32), Arg::U32(a.msg_stride as u32));
        self.launch(
            "inkg_ctrl_down",
            (rank.div_ceil(WPC) as u32, r.div_ceil(RT) as u32),
            (WPC * 32) as u32,
            0,
            &[Arg::Ptr(pc), cs, Arg::Ptr(pm), ms, Arg::Ptr(pd), Arg::U32(n as u32), Arg::U32(rank as u32), Arg::F32(a.eps), Arg::U32(r as u32), Arg::Ptr(pgs)],
        )?;
        self.launch(
            "inkg_ctrl_up",
            (n.div_ceil(128) as u32, r as u32),
            128,
            0,
            &[Arg::Ptr(pc), cs, Arg::Ptr(pm), ms, Arg::Ptr(pg), Arg::Ptr(pf), Arg::Ptr(pgs), Arg::U32(n as u32), Arg::U32(rank as u32), Arg::Ptr(po)],
        )?;
        if let Some(w) = a.post {
            let pw = self.ptr_f32x4(w, n, what)?;
            self.launch("inkg_rownorm", (r as u32, 1), row_threads(n), 0, &[Arg::Ptr(po), Arg::U32(n as u32), Arg::Ptr(pw), Arg::F32(a.post_eps)])?;
        }
        Ok(())
    }
}
