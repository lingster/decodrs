//! [`crate::q4::Qwen4Ops::q4_ple`] on the NVIDIA backend, host side
//! (`kernels/q4g_ple.ptx`, two launches; a third first when the pending
//! combine `add` is given: `q4g_mix_pre` in its combine-only mode, the
//! mixer's arithmetic): `q4g_ple_gate` (one CTA per row:
//! the three grouped norms, the per-stream gates, the conv input `c` into
//! scratch) and `q4g_ple_conv` (a thread per channel and sequence: the
//! dilated causal conv over the sequence's rows and history, the residual
//! update, the new history). Only the thread of (sequence, channel) reads
//! and rewrites that history word: no race, any number of sequences.
//!
//! # Accuracy against `CpuBackend`
//!
//! Squares and dots in f32 (the cpu: f64), `exp` of the sigmoid / silu by
//! `ex2.approx`; the conv sum, the gate's signed square root and the
//! residual update are the cpu's operations in its order.

use super::q4_glue::{check_width, row_threads};
use super::{Arg, NvBackend};
use crate::q4::Q4Ple;
use crate::{Error, Result, View};

impl NvBackend {
    pub(crate) fn q4_ple_impl(&mut self, a: &Q4Ple) -> Result<()> {
        let (n, hc, what) = (a.n, a.hc, "q4_ple");
        check_width(what, n, hc)?;
        if a.n_conv != 4 || a.dil != 3 {
            return Err(Error::Shape(format!("{what}: conv {} dilation {} (the device kernel takes 4, 3)", a.n_conv, a.dil)));
        }
        let rows = a.rows;
        if rows.n_rows == 0 || rows.n_seqs == 0 {
            return Ok(());
        }
        if rows.n_seqs > 65535 {
            return Err(Error::Shape(format!("{what}: {} sequences exceed one grid", rows.n_seqs)));
        }
        let (r, w) = (rows.n_rows, hc * n);
        if a.add.is_some() {
            // the pending combine first: q4g_mix_pre with xn = 0 (combine only)
            let mut args = vec![Arg::U32(n as u32), Arg::Ptr(self.ptr_f32x4(a.res, r * w, what)?)];
            args.extend(self.mix_add_args(a.add.as_ref(), r, n, hc, what)?);
            args.extend([Arg::Ptr(0), Arg::Ptr(0), Arg::F32(0.0)]);
            self.launch("q4g_mix_pre", (r as u32, 1), row_threads(n), 0, &args)?;
        }
        let c: View = self.scratch("q4g_ple_c", r * w * 4)?.into();
        let gate: View = self.scratch("q4g_ple_g", r * hc * 4)?.into();
        let (pc, pg) = (self.ptr_f32x4(c, r * w, what)?, self.ptr_f32x4(gate, r * hc, what)?);
        let pres = self.ptr_f32x4(a.res, r * w, what)?;
        let pval = self.ptr_f32x4(a.value, r * n, what)?;
        let args = [
            Arg::U32(n as u32),
            Arg::Ptr(self.ptr_f32x4(a.key_raw, r * w, what)?),
            Arg::Ptr(pval),
            Arg::Ptr(pres),
            Arg::Ptr(self.ptr_f32x4(a.norm_key, w, what)?),
            Arg::Ptr(self.ptr_f32x4(a.norm_query, w, what)?),
            Arg::Ptr(self.ptr_f32x4(a.norm_conv, w, what)?),
            Arg::F32(a.eps),
            Arg::F32(1.0 / (n as f32).sqrt()),
            Arg::Ptr(pc),
            Arg::Ptr(pg),
        ];
        self.launch("q4g_ple_gate", (r as u32, 1), row_threads(n), 0, &args)?;
        let st = &a.hist;
        if (st.pool.off + st.off) % 4 != 0 || st.block_bytes % 4 != 0 {
            return Err(Error::Shape(format!("{what}: history must be f32 aligned")));
        }
        let pool = self.dev(st.pool.buf)?.ptr + st.pool.off as u64;
        let pspan = self.ptr(rows.span, rows.n_seqs * 8)?;
        let pblk = self.ptr(st.blocks, rows.n_seqs * 4)?;
        let args = [
            Arg::Ptr(pspan),
            Arg::Ptr(pc),
            Arg::Ptr(pval),
            Arg::Ptr(pg),
            Arg::Ptr(pres),
            Arg::Ptr(self.ptr_f32(a.taps, w * 4)?),
            Arg::Ptr(pool),
            Arg::Ptr(pblk),
            Arg::Ptr(st.block_bytes as u64),
            Arg::Ptr(st.off as u64),
            Arg::U32(n as u32),
        ];
        self.launch("q4g_ple_conv", (w.div_ceil(128) as u32, rows.n_seqs as u32), 128, 0, &args)
    }
}
