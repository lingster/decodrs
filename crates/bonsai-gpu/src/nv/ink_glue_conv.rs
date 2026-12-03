//! [`crate::ink::InklingOps::ink_conv`] on the NVIDIA backend
//! (`kernels/inkg_conv.ptx`, one launch): the short conv over the rows of
//! many sequences with per-sequence history, optional residual, and the
//! MoE weighted sum as its input. Bit-identical to `CpuBackend` (same
//! operations in the same order, no fma).
//!
//! The launch is planned from the host hint `max_seq_rows` of
//! [`crate::ink::InkRows`] (`n_seqs * ceil(max_seq_rows / CH)` thread rows);
//! a thread walks every `mch`-th chunk of its sequence, so a hint smaller
//! than the longest span still gives the right result (with less
//! parallelism). The spans live on the device, so the hint cannot be
//! checked on the host without a read-back; a hint above `n_rows` is
//! clamped.

use super::{Arg, NvBackend};
use crate::ink::{ConvIn, InkConv};
use crate::{Error, Result};

/// Rows of one sequence per thread (`CH` in the kernel).
const CH: usize = 8;
/// Slots of the MoE sum the kernel takes.
const K_MAX: usize = 32;

impl NvBackend {
    pub(crate) fn ink_conv_impl(&mut self, a: &InkConv) -> Result<()> {
        let (ch, rows) = (a.channels, a.rows);
        if a.n_conv != 4 {
            return Err(Error::Shape(format!("ink_conv: n_conv {} (the device kernel takes 4)", a.n_conv)));
        }
        if rows.n_rows == 0 || rows.n_seqs == 0 || ch == 0 {
            return Ok(());
        }
        let r = rows.n_rows;
        let (px, pw, k) = match a.x {
            ConvIn::Plain(x) => (self.ptr_f32(x, r * ch)?, 0, 0),
            ConvIn::Weighted { src, w, k } => {
                if k == 0 || k > K_MAX {
                    return Err(Error::Shape(format!("ink_conv: {k} MoE slots (1..={K_MAX})")));
                }
                (self.ptr_f32(src, r * k * ch)?, self.ptr_f32(w, r * k)?, k)
            }
        };
        let pt = self.ptr_f32x4(a.taps, ch * 4, "ink_conv taps")?;
        let ps = self.ptr(rows.span, rows.n_seqs * 8)?;
        if ps % 8 != 0 {
            return Err(Error::Shape("ink_conv: span table must be 8-byte aligned".into()));
        }
        let pb = self.ptr(a.state.blocks, rows.n_seqs * 4)?;
        let st = &a.state;
        let pool = self.dev(st.pool.buf)?;
        let pool_ptr = pool.ptr + st.pool.off as u64;
        if (st.pool.off + st.off) % 4 != 0 || st.block_bytes % 4 != 0 {
            return Err(Error::Shape("ink_conv: state must be f32 aligned".into()));
        }
        let pr = match a.res {
            Some(v) => self.ptr_f32(v, r * ch)?,
            None => 0,
        };
        let py = self.ptr_f32(a.y, r * ch)?;
        let mch = rows.max_seq_rows.clamp(1, r).div_ceil(CH);
        let grid_y = rows.n_seqs * mch;
        if grid_y > 65535 {
            return Err(Error::Shape(format!("ink_conv: {} sequences x {mch} chunks exceed one grid", rows.n_seqs)));
        }
        let scale = 1.0 / ((a.n_conv + 1) as f32).sqrt();
        let args = [
            Arg::Ptr(ps),
            Arg::U32(mch as u32),
            Arg::Ptr(px),
            Arg::Ptr(pw),
            Arg::U32(k as u32),
            Arg::Ptr(pt),
            Arg::Ptr(pool_ptr),
            Arg::Ptr(pb),
            Arg::Ptr(st.block_bytes as u64),
            Arg::Ptr(st.off as u64),
            Arg::Ptr(pr),
            Arg::Ptr(py),
            Arg::U32(ch as u32),
            Arg::F32(scale),
        ];
        self.launch("inkg_conv", (ch.div_ceil(128) as u32, grid_y as u32), 128, 0, &args)
    }
}
