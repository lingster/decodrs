//! [`crate::q4::Qwen4Ops::q4_gdn`] on the NVIDIA backend: three launches
//! for all rows of all sequences of a call.
//!
//! 1. `q4g_conv` (`kernels/q4_gdn_conv.ptx`): conv of width 4 with the
//!    sequence's history, silu, per-head L2 norm of q and k, into the
//!    scratch `y` (`[R][C]`); rewrites the history.
//! 2. `q4g_rec` (`kernels/q4_gdn_rec.ptx`): 4 CTAs per (value head,
//!    sequence), each with a quarter of the head's state in registers for
//!    the call; runs the sequence's rows in order, raw outputs into `out`.
//! 3. `q4g_norm` (same file): the per-head RMS norm with `norm` and the
//!    sigmoid gate from `z`, in place.
//!
//! The work of a row never depends on the other rows of the call or on how
//! a sequence's rows are cut into calls (the same instructions in the same
//! order run for every row; the state round-trips through memory exactly).
//!
//! Accuracy against `CpuBackend`: the CPU sums the dot products and squares
//! in f64, the device in f32 (fma chains, fixed trees); `exp` and the
//! softplus logarithm are `ex2.approx` / `lg2.approx`; the CPU adds the
//! delta as `m + d k` with two roundings, the device with one fma. See
//! `tests/q4_gdn.rs` for the measured differences.

use super::{Arg, NvBackend};
use crate::q4::Q4Gdn;
use crate::{Error, Result};

/// Head size the kernels take.
const D: usize = 128;
/// Rows of one sequence per conv thread (`CH` in q4_gdn_conv.ptx).
const CH: usize = 8;
/// Longest per-sequence span handled by the fused 3-into-1 launch (`TB` in q4_gdn_fused.ptx).
const FUSED_MAX: usize = 16;

fn gdn_fused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("DECODRS_Q4_GDN_FUSED").is_ok_and(|v| v == "0"))
}

fn shape(msg: String) -> Error {
    Error::Shape(msg)
}

impl NvBackend {
    pub(crate) fn q4_gdn_impl(&mut self, a: &Q4Gdn) -> Result<()> {
        let (hk, hv, d, rows) = (a.hk, a.hv, a.d, a.rows);
        if d != D || a.n_conv != 4 || hk == 0 || hv % hk != 0 || hv > 65535 {
            return Err(shape(format!("q4_gdn: head size {d} (128), conv {} (4), {hk} key / {hv} value heads", a.n_conv)));
        }
        if rows.n_rows == 0 || rows.n_seqs == 0 {
            return Ok(());
        }
        let (r, c) = (rows.n_rows, 2 * hk * d + hv * d);
        let ps = self.ptr(rows.span, rows.n_seqs * 8)?;
        if ps % 8 != 0 {
            return Err(shape("q4_gdn: span table must be 8-byte aligned".into()));
        }
        if gdn_fused() && rows.max_seq_rows <= FUSED_MAX && rows.n_seqs <= 65535 && 4 * hv <= u32::MAX as usize {
            return self.q4_gdn_fused(a, ps, c);
        }
        let py = {
            let b = self.scratch("q4_gdn_y", r * c * 4)?;
            self.ptr(b.into(), r * c * 4)?
        };
        self.q4_gdn_conv(a, ps, py, c)?;
        self.q4_gdn_rec(a, ps, py)
    }

    fn q4_gdn_fused(&mut self, a: &Q4Gdn, ps: u64, c: usize) -> Result<()> {
        let rows = a.rows;
        let (r, hk, hv) = (rows.n_rows, a.hk, a.hv);
        let cs = &a.conv;
        let ss = &a.state;
        if (cs.pool.off + cs.off) % 4 != 0 || cs.block_bytes % 4 != 0 {
            return Err(shape("q4_gdn: conv history must be f32 aligned".into()));
        }
        if (ss.pool.off + ss.off) % 16 != 0 || ss.block_bytes % 16 != 0 {
            return Err(shape("q4_gdn: recurrent state must be 16-byte aligned".into()));
        }
        let cpool = self.dev(cs.pool.buf)?.ptr + cs.pool.off as u64;
        let spool = self.dev(ss.pool.buf)?.ptr + ss.pool.off as u64;
        let pcnt = self.zeroed_scratch("q4g_fused_cnt", rows.n_seqs * (hk + hv) * 4)?;
        let args = [
            Arg::Ptr(ps),
            Arg::Ptr(self.ptr_f32(a.qkv, r * c)?),
            Arg::Ptr(self.ptr_f32x4(a.taps, c * 4, "q4_gdn taps")?),
            Arg::Ptr(self.ptr_f32(a.alpha, r * hv)?),
            Arg::Ptr(self.ptr_f32(a.beta, r * hv)?),
            Arg::Ptr(self.ptr_f32(a.dt_bias, hv)?),
            Arg::Ptr(self.ptr_f32(a.a, hv)?),
            Arg::Ptr(self.ptr_f32x4(a.z, r * hv * D, "q4_gdn z")?),
            Arg::Ptr(self.ptr_f32x4(a.norm, D, "q4_gdn norm")?),
            Arg::Ptr(cpool),
            Arg::Ptr(self.ptr(cs.blocks, rows.n_seqs * 4)?),
            Arg::Ptr(cs.block_bytes as u64),
            Arg::Ptr(cs.off as u64),
            Arg::Ptr(spool),
            Arg::Ptr(self.ptr(ss.blocks, rows.n_seqs * 4)?),
            Arg::Ptr(ss.block_bytes as u64),
            Arg::Ptr(ss.off as u64),
            Arg::Ptr(self.ptr_f32x4(a.out, r * hv * D, "q4_gdn out")?),
            Arg::Ptr(pcnt),
            Arg::U32(hk as u32),
            Arg::U32(hv as u32),
            Arg::F32(a.l2_eps),
            Arg::F32(a.eps),
            Arg::F32(1.0 / (D as f32).sqrt()),
        ];
        self.launch("q4g_fused", ((4 * hv) as u32, rows.n_seqs as u32), 256, 0, &args)
    }

    fn q4_gdn_conv(&mut self, a: &Q4Gdn, ps: u64, py: u64, c: usize) -> Result<()> {
        let rows = a.rows;
        let r = rows.n_rows;
        let pq = self.ptr_f32(a.qkv, r * c)?;
        let pt = self.ptr_f32x4(a.taps, c * 4, "q4_gdn taps")?;
        let st = &a.conv;
        if (st.pool.off + st.off) % 4 != 0 || st.block_bytes % 4 != 0 {
            return Err(shape("q4_gdn: conv history must be f32 aligned".into()));
        }
        let pool = self.dev(st.pool.buf)?.ptr + st.pool.off as u64;
        let pb = self.ptr(st.blocks, rows.n_seqs * 4)?;
        let mch = rows.max_seq_rows.clamp(1, r).div_ceil(CH);
        let grid_y = rows.n_seqs * mch;
        if grid_y > 65535 {
            return Err(shape(format!("q4_gdn: {} sequences x {mch} chunks exceed one grid", rows.n_seqs)));
        }
        let args = [
            Arg::Ptr(ps),
            Arg::U32(mch as u32),
            Arg::Ptr(pq),
            Arg::Ptr(pt),
            Arg::Ptr(pool),
            Arg::Ptr(pb),
            Arg::Ptr(st.block_bytes as u64),
            Arg::Ptr(st.off as u64),
            Arg::Ptr(py),
            Arg::U32(c as u32),
            Arg::U32((2 * a.hk * D) as u32),
            Arg::F32(a.l2_eps),
        ];
        self.launch("q4g_conv", ((c / 128) as u32, grid_y as u32), 128, 0, &args)
    }

    fn q4_gdn_rec(&mut self, a: &Q4Gdn, ps: u64, py: u64) -> Result<()> {
        let rows = a.rows;
        let (r, hv) = (rows.n_rows, a.hv);
        let st = &a.state;
        if (st.pool.off + st.off) % 16 != 0 || st.block_bytes % 16 != 0 {
            return Err(shape("q4_gdn: recurrent state must be 16-byte aligned".into()));
        }
        if rows.n_seqs > 65535 || 4 * hv > u32::MAX as usize {
            return Err(shape(format!("q4_gdn: {} sequences exceed one grid", rows.n_seqs)));
        }
        let pool = self.dev(st.pool.buf)?.ptr + st.pool.off as u64;
        let pout = self.ptr_f32x4(a.out, r * hv * D, "q4_gdn out")?;
        let args = [
            Arg::Ptr(ps),
            Arg::Ptr(py),
            Arg::Ptr(self.ptr_f32(a.alpha, r * hv)?),
            Arg::Ptr(self.ptr_f32(a.beta, r * hv)?),
            Arg::Ptr(self.ptr_f32(a.dt_bias, hv)?),
            Arg::Ptr(self.ptr_f32(a.a, hv)?),
            Arg::Ptr(pool),
            Arg::Ptr(self.ptr(st.blocks, rows.n_seqs * 4)?),
            Arg::Ptr(st.block_bytes as u64),
            Arg::Ptr(st.off as u64),
            Arg::Ptr(pout),
            Arg::U32(a.hk as u32),
            Arg::U32(hv as u32),
            Arg::F32(1.0 / (D as f32).sqrt()),
        ];
        self.launch("q4g_rec", ((4 * hv) as u32, rows.n_seqs as u32), 256, 0, &args)?;
        let args = [
            Arg::Ptr(self.ptr_f32x4(a.z, r * hv * D, "q4_gdn z")?),
            Arg::Ptr(self.ptr_f32x4(a.norm, D, "q4_gdn norm")?),
            Arg::Ptr(pout),
            Arg::U32((r * hv) as u32),
            Arg::F32(a.eps),
        ];
        self.launch_1d("q4g_norm", r * hv * 32, 256, &args)
    }
}
