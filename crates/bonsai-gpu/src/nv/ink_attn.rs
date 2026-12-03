//! [`InklingOps::ink_attention`](crate::ink::InklingOps) on the NVIDIA
//! backend (`kernels/ink_attn.ptx`): every row's visible keys are cut into
//! chunks of [`INK_CHUNK`] keys counted from its first visible key; one CTA
//! per (chunk, row, KV head) writes a partial-softmax record per query head
//! (`ink_attn_part`), and `ink_attn_merge` folds a row's records in chunk
//! order with the zero sink logit and applies the gate. The cut depends on
//! the row's position and the window only, so a row's output is bitwise
//! independent of the other rows of the call.

use super::{Arg, NvBackend};
use crate::ink::{InkAttn, KvPages};
use crate::{Error, Result};

/// Keys per chunk of `ink_attn_part` (`CK` in the kernel).
pub const INK_CHUNK: usize = 256;
/// The shapes the kernels are written for (`G`, `HD`, `NREL` in the kernels).
pub(crate) const INK_GROUP: usize = 3;
pub(crate) const INK_HD: usize = 128;
pub(crate) const INK_NREL: usize = 16;

/// A [`KvPages`] as kernel arguments.
pub(crate) struct KvDev {
    pub kbase: u64,
    pub vbase: u64,
    pub table: u64,
    pub stride: u32,
    pub wrap: u32,
    pub page_rows: u32,
    pub block_bytes: u64,
}

impl KvDev {
    /// `table, table_stride, wrap, page_rows, block_bytes` in kernel order.
    pub fn args(&self) -> [Arg; 5] {
        [Arg::Ptr(self.table), Arg::U32(self.stride), Arg::U32(self.wrap), Arg::U32(self.page_rows), Arg::Ptr(self.block_bytes)]
    }
}

impl NvBackend {
    /// Check `kv` and resolve its pointers (`n_seqs` table rows).
    pub(crate) fn kv_dev(&self, kv: &KvPages, n_seqs: usize) -> Result<KvDev> {
        if kv.page_rows == 0 || kv.table_stride == 0 || (kv.wrap > 0 && kv.wrap > kv.table_stride) {
            return Err(Error::Shape("ink kv pages: page_rows, table_stride and wrap".into()));
        }
        if kv.block_bytes % 8 != 0 || kv.k_off % 8 != 0 || kv.v_off % 8 != 0 || kv.page_rows > u32::MAX as usize {
            return Err(Error::Shape("ink kv pages: block_bytes, k_off and v_off are multiples of 8".into()));
        }
        let pool = self.ptr(kv.pool, 0)?;
        if pool % 8 != 0 {
            return Err(Error::Shape("ink kv pages: the pool is 8-byte aligned".into()));
        }
        Ok(KvDev {
            kbase: pool + kv.k_off as u64,
            vbase: pool + kv.v_off as u64,
            table: self.ptr(kv.table, n_seqs * kv.table_stride * 4)?,
            stride: kv.table_stride as u32,
            wrap: kv.wrap as u32,
            page_rows: kv.page_rows as u32,
            block_bytes: kv.block_bytes as u64,
        })
    }

    /// Shapes the Inkling attention kernels serve.
    pub(crate) fn ink_attn_shape(n_head: usize, n_head_kv: usize, hd: usize, n_rel: usize) -> Result<()> {
        if hd != INK_HD || n_rel != INK_NREL || n_head_kv == 0 || n_head != INK_GROUP * n_head_kv {
            return Err(Error::Shape(format!(
                "ink attention kernels serve head dim {INK_HD}, {INK_NREL} relative dims and {INK_GROUP} query heads per KV head (got {hd}, {n_rel}, {n_head} / {n_head_kv})"
            )));
        }
        Ok(())
    }

    pub(crate) fn ink_attention_nv(&mut self, a: &InkAttn) -> Result<()> {
        let (nr, nh, nkv) = (a.rows.n_rows, a.n_head, a.n_head_kv);
        Self::ink_attn_shape(nh, nkv, a.hd, a.n_rel)?;
        if nr == 0 {
            return Ok(());
        }
        let kv = &a.kv;
        if kv.wrap > 0 && a.window > 0 && a.rows.max_seq_rows + a.window > kv.wrap * kv.page_rows + 1 {
            return Err(Error::Shape(format!("ink_attention: {} rows of one sequence overflow a ring of {} blocks", a.rows.max_seq_rows, kv.wrap)));
        }
        let qw = nh * INK_HD;
        let kd = self.kv_dev(kv, a.rows.n_seqs)?;
        let q = self.ptr_f32(a.q, nr * qw)?;
        let r = self.ptr_f32(a.r, nr * nh * INK_NREL)?;
        let sink = self.ptr_f32(a.sink, nr * nh)?;
        let relb = self.ptr_f32(a.rel_bias, a.extent * INK_NREL)?;
        let out = self.ptr_f32(a.out, nr * qw)?;
        let gate = match a.gate {
            Some(g) => self.ptr_f32(g, nr * qw)?,
            None => 0,
        };
        let pos = self.ptr(a.rows.pos, nr * 4)?;
        let seq = self.ptr(a.rows.seq, nr * 4)?;
        // the most keys a row sees (the host hint), in chunks
        let keys = if a.window > 0 { a.window.min(a.rows.max_kv) } else { a.rows.max_kv };
        let maxch = keys.div_ceil(INK_CHUNK).max(1);
        let rec = (INK_HD + 2) * 4;
        let part = self.scratch("ink_attn_part", nr * nh * maxch * rec)?;
        let pp = self.ptr(part.into(), nr * nh * maxch * rec)?;
        let [tbl, stride, wrap, prows, bb] = kd.args();
        self.launch(
            "ink_attn_part",
            (maxch as u32, (nr * nkv) as u32),
            128,
            0,
            &[
                Arg::Ptr(q),
                Arg::Ptr(r),
                Arg::Ptr(sink),
                Arg::Ptr(relb),
                Arg::U32(a.extent as u32),
                Arg::U32(a.window as u32),
                Arg::Ptr(kd.kbase),
                Arg::Ptr(kd.vbase),
                tbl,
                stride,
                wrap,
                prows,
                bb,
                Arg::Ptr(pos),
                Arg::Ptr(seq),
                Arg::Ptr(pp),
                Arg::U32(nh as u32),
                Arg::U32(nkv as u32),
                Arg::F32(a.scale),
                Arg::U32(maxch as u32),
            ],
        )?;
        self.launch(
            "ink_attn_merge",
            (nh as u32, nr as u32),
            128,
            0,
            &[Arg::Ptr(pp), Arg::Ptr(out), Arg::Ptr(gate), Arg::Ptr(pos), Arg::U32(nh as u32), Arg::U32(a.window as u32), Arg::U32(maxch as u32)],
        )
    }
}
