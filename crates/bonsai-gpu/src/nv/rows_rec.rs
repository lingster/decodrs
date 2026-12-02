//! Multi-sequence serving: the recurrent ops of a batched decode pass in
//! one launch for all rows (`kernels/rows_rec.ptx`), each row with its own
//! state. Bit-identical per row to the one-sequence, one-token ops.

use super::{Arg, NvBackend};
use crate::{Backend, Error, GdnArgs, Result, View};

impl NvBackend {
    /// Device table of the rows' state offsets (bytes, from row 0's state)
    /// and row 0's state view. The offsets are the same for every layer of a
    /// pass (and usually for every pass), so the table is uploaded only when
    /// they change.
    fn rows_rel(&mut self, states: &[View]) -> Result<u64> {
        let base = states[0];
        if states.iter().any(|s| s.buf != base.buf) {
            return Err(Error::Shape("rows: the sequences' states must live in one buffer".into()));
        }
        let rel: Vec<u64> = states.iter().map(|s| (s.off as u64).wrapping_sub(base.off as u64)).collect();
        let bytes = rel.len() * 8;
        if self.rows_rel_host != rel {
            // queued kernels may still read the old table
            self.sync()?;
            let buf = self.scratch("rows_rel", bytes.max(16 * 8))?;
            let raw: Vec<u8> = rel.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.upload(buf.into(), &raw)?;
            self.rows_rel_host = rel;
        }
        let buf = self.scratch("rows_rel", bytes.max(16 * 8))?;
        self.ptr(buf.into(), bytes)
    }

    pub(crate) fn conv_silu_rows_impl(&mut self, x: View, states: &[View], kernel: View, y: View, ch: usize, ks: usize) -> Result<()> {
        let n = states.len();
        if n == 0 {
            return Ok(());
        }
        if !(2..=8).contains(&ks) {
            return Err(Error::Shape("conv_silu_rows: kernel size must be 2..=8".into()));
        }
        for s in states {
            self.ptr_f32(*s, ch * (ks - 1))?;
        }
        let prel = self.rows_rel(states)?;
        let args = [
            Arg::Ptr(self.ptr_f32(x, n * ch)?),
            Arg::Ptr(self.ptr_f32(states[0], ch * (ks - 1))?),
            Arg::Ptr(prel),
            Arg::Ptr(self.ptr_f32(kernel, ch * ks)?),
            Arg::Ptr(self.ptr_f32(y, n * ch)?),
            Arg::U32(ch as u32),
            Arg::U32(ks as u32),
        ];
        self.launch("conv_silu_rows", (ch.div_ceil(128) as u32, n as u32), 128, 0, &args)
    }

    /// Returns `Ok(false)` for a shape the kernel does not take.
    pub(crate) fn gdn_delta_rows_impl(&mut self, a: &GdnArgs, gate_stride: usize, states: &[View]) -> Result<bool> {
        let (n, hk, hv, s) = (states.len(), a.hk, a.hv, a.s);
        if n == 0 {
            return Ok(true);
        }
        if !s.is_power_of_two() || !(32..=128).contains(&s) || hk == 0 || hv == 0 || gate_stride < hv {
            return Ok(false);
        }
        for st in states {
            self.ptr_f32(*st, hv * s * s)?;
        }
        let prel = self.rows_rel(states)?;
        let w = 2 * hk * s + hv * s;
        let args = [
            Arg::Ptr(self.ptr_f32(a.qkv, n * w)?),
            Arg::Ptr(self.ptr_f32(a.alpha, (n - 1) * gate_stride + hv)?),
            Arg::Ptr(self.ptr_f32(a.beta, (n - 1) * gate_stride + hv)?),
            Arg::Ptr(self.ptr_f32(a.dt_bias, hv)?),
            Arg::Ptr(self.ptr_f32(a.a, hv)?),
            Arg::Ptr(self.ptr_f32(states[0], hv * s * s)?),
            Arg::Ptr(self.ptr_f32(a.out, n * hv * s)?),
            Arg::Ptr(prel),
            Arg::U32(gate_stride as u32),
            Arg::U32(hk as u32),
            Arg::U32(hv as u32),
            Arg::U32(s as u32),
            Arg::F32(a.eps),
            Arg::F32(1.0 / (s as f32).sqrt()),
        ];
        let smem = (s * (s + 1) * 4 + 8 * s + 48) as u32;
        if !self.gdn_rows_rec_smem_set {
            self.set_max_smem("gdn_delta_rows", (128 * 129 * 4 + 8 * 128 + 48) as u32)?;
            self.gdn_rows_rec_smem_set = true;
        }
        self.launch("gdn_delta_rows", (hv as u32, n as u32), s as u32, smem, &args)?;
        Ok(true)
    }
}
