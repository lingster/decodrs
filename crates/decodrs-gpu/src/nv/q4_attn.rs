//! The `qwen4exp` attention ops on the NVIDIA backend: shapes the kernels
//! serve and the cache layout ([`Q4Pages`]) as kernel arguments. The ops:
//! [`super::q4_attn_prep`] (`kernels/q4_prep.ptx`), [`super::q4_select`]
//! (`kernels/q4_score.ptx`, `kernels/q4_topk.ptx`) and
//! [`super::q4_attention`] (`kernels/q4_attn.ptx`).

use super::{Arg, NvBackend};
use crate::q4::Q4Pages;
use crate::{Error, Result};

/// Head dim, rotated dims, indexer head dim the kernels are written for.
pub(crate) const Q4_HD: usize = 256;
pub(crate) const Q4_NROT: usize = 64;
pub(crate) const Q4_IHD: usize = 128;
/// Query heads per CTA with a kernel (`G` in `kernels/q4_attn*.ptx`): all 12
/// of a Qwen3.8 KV head or half of them, all 8 of a Qwen4-35B-A3B KV head or
/// half of them, the 2 of small test models.
pub(crate) const Q4_GROUPS: [(usize, &str); 5] = [(12, "q4_attn"), (6, "q4_attn_h6"), (8, "q4_attn_g8"), (4, "q4_attn_h4"), (2, "q4_attn_g2")];
/// Query heads per CTA with a planar Q4_0 KV kernel (`kv_q4 = true`).
pub(crate) const Q4_Q4_GROUPS: [(usize, &str); 3] = [(6, "q4_attn_q4_h6"), (4, "q4_attn_q4_h4"), (2, "q4_attn_q4_g2")];
/// Indexer heads with score kernels (`IH` in `kernels/q4_score*.ptx`): the
/// entry for tiles of one row and the one for tiles of 8 rows.
pub(crate) const Q4_IHEADS: [(usize, &str, &str); 2] = [(4, "q4_score", "q4_score_t8"), (2, "q4_score_h2", "q4_score_h2")];

pub(crate) fn shape(what: &str, msg: String) -> Error {
    Error::Shape(format!("{what}: {msg}"))
}

/// A [`Q4Pages`] as kernel arguments: the bases of K, V, raw and pooled rows
/// (each `pool + offset`), the page table of the call's sequences.
pub(crate) struct Q4Dev {
    pub kbase: u64,
    pub vbase: u64,
    pub rbase: u64,
    pub obase: u64,
    pub table: u64,
    pub stride: u32,
    pub page_rows: u32,
    pub block_bytes: u64,
}

impl Q4Dev {
    /// `table, table_stride, page_rows, block_bytes` in kernel order.
    pub fn args(&self) -> [Arg; 4] {
        [Arg::Ptr(self.table), Arg::U32(self.stride), Arg::U32(self.page_rows), Arg::Ptr(self.block_bytes)]
    }
}

impl NvBackend {
    /// Check a q4 cache layout (a plain page table, pages of whole pools,
    /// 16-byte aligned rows) and resolve its pointers.
    pub(crate) fn q4_dev(&self, what: &str, c: &Q4Pages, n_seqs: usize, ratio: usize) -> Result<Q4Dev> {
        let kv = &c.kv;
        if kv.page_rows == 0 || kv.table_stride == 0 || kv.wrap != 0 || (ratio > 0 && kv.page_rows % ratio != 0) {
            return Err(shape(what, "pages: page_rows (a multiple of the pool ratio), table_stride, no ring".into()));
        }
        let offs = [kv.block_bytes, kv.k_off, kv.v_off, c.raw_off, c.pooled_off];
        if offs.iter().any(|o| o % 16 != 0) || kv.page_rows > u32::MAX as usize {
            return Err(shape(what, "pages: block_bytes and every row offset are multiples of 16".into()));
        }
        let pool = self.ptr(kv.pool, 0)?;
        if pool % 16 != 0 {
            return Err(shape(what, "pages: the pool is 16-byte aligned".into()));
        }
        Ok(Q4Dev {
            kbase: pool + kv.k_off as u64,
            vbase: pool + kv.v_off as u64,
            rbase: pool + c.raw_off as u64,
            obase: pool + c.pooled_off as u64,
            table: self.ptr(kv.table, n_seqs * kv.table_stride * 4)?,
            stride: kv.table_stride as u32,
            page_rows: kv.page_rows as u32,
            block_bytes: kv.block_bytes as u64,
        })
    }

    /// The indexer shape the kernels serve.
    pub(crate) fn q4_idx_shape(what: &str, idx_heads: usize, idx_hd: usize, ratio: usize) -> Result<()> {
        if idx_hd != Q4_IHD || idx_heads == 0 || idx_heads % 2 != 0 || ratio == 0 {
            return Err(shape(what, format!("indexer: an even number of heads of {Q4_IHD}, ratio > 0 (got {idx_heads} x {idx_hd}, ratio {ratio})")));
        }
        Ok(())
    }
}
