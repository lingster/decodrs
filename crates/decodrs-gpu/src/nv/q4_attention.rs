//! [`Qwen4Ops::q4_attention`](crate::q4::Qwen4Ops) on the NVIDIA backend:
//! `kernels/q4_attn.ptx` (one CTA per (chunk of a row's key list, row, KV
//! head) writes partial-softmax records for the 12 query heads of the KV
//! head) and `kernels/q4_attn_merge.ptx` (per row and head, the records in
//! chunk order, then the gate).
//!
//! A row's list is dense (`0..=p`) or gathered (the selected pools' positions
//! and the tail); chunks are fixed blocks of [`Q4_CHUNK`] entries of that
//! list, so a row's bits depend on its query, its list and the cache only.

use super::q4_attn::{shape, Q4_GROUPS, Q4_HD};
use super::{Arg, NvBackend};
use crate::q4::Q4Attn;
use crate::Result;

/// Key-list entries per chunk (a multiple of the kernel's 128-entry sub-block).
pub const Q4_CHUNK: usize = 256;
/// f32 per record: m, l, padding, acc[256].
const Q4_REC: usize = Q4_HD + 4;

impl NvBackend {
    pub(crate) fn q4_attention_nv(&mut self, a: &Q4Attn) -> Result<()> {
        const W: &str = "q4_attention";
        let (nr, nh, nkv) = (a.rows.n_rows, a.n_head, a.n_head_kv);
        let entry = Q4_GROUPS.iter().find(|g| nkv > 0 && nh == g.0 * nkv).map(|g| g.1);
        let Some(entry) = entry.filter(|_| a.hd == Q4_HD) else {
            return Err(shape(W, format!("the kernels serve head dim {Q4_HD} and {:?} query heads per KV head (got {}, {nh} / {nkv})", Q4_GROUPS.map(|g| g.0), a.hd)));
        };
        if a.sel.is_some() && (a.ratio == 0 || a.n_top == 0) {
            return Err(shape(W, "a selection needs ratio > 0 and n_top > 0".into()));
        }
        if nr == 0 {
            return Ok(());
        }
        let c = self.q4_dev(W, &a.cache, a.rows.n_seqs, a.ratio)?;
        if a.shared_keys % a.cache.kv.page_rows != 0 {
            return Err(shape(W, format!("shared_keys {} is not a multiple of {} rows", a.shared_keys, a.cache.kv.page_rows)));
        }
        let hd = Q4_HD;
        let q = self.ptr_f32(a.q, nr * nh * hd)?;
        let gate_len = (nr * nh - 1) * a.gate_stride + hd;
        let gate = self.ptr_f32(a.gate, gate_len)?;
        let out = self.ptr_f32(a.out, nr * nh * hd)?;
        if q % 16 != 0 || out % 16 != 0 {
            return Err(shape(W, "q and out are 16-byte aligned".into()));
        }
        let (sel, ratio, ntop) = match a.sel {
            Some(s) => (self.ptr(s, nr * a.n_top * 4)?, a.ratio, a.n_top),
            None => (0, 0, 0),
        };
        // the longest list a row of the call can have
        let max_keys = if sel != 0 { a.rows.max_kv.min(ntop * ratio + ratio - 1) } else { a.rows.max_kv };
        let maxch = max_keys.div_ceil(Q4_CHUNK).max(1);
        let pos = self.ptr(a.rows.pos, nr * 4)?;
        let seq = self.ptr(a.rows.seq, nr * 4)?;
        let part_bytes = nr * nh * maxch * Q4_REC * 4;
        let part = self.scratch("q4_attn_part", part_bytes)?;
        let pp = self.ptr(part.into(), part_bytes)?;
        let [tbl, stride, prows, bb] = c.args();
        self.launch(
            entry,
            (maxch as u32, (nr * nkv) as u32),
            128,
            0,
            &[
                Arg::Ptr(q),
                Arg::Ptr(c.kbase),
                Arg::Ptr(c.vbase),
                tbl,
                stride,
                prows,
                bb,
                Arg::Ptr(pos),
                Arg::Ptr(seq),
                Arg::Ptr(sel),
                Arg::U32(ratio as u32),
                Arg::U32(ntop as u32),
                Arg::Ptr(pp),
                Arg::U32(nh as u32),
                Arg::U32(nkv as u32),
                Arg::F32(a.scale),
                Arg::U32(maxch as u32),
                Arg::U32(Q4_CHUNK as u32),
            ],
        )?;
        self.launch(
            "q4_attn_merge",
            (nh as u32, nr as u32),
            64,
            0,
            &[
                Arg::Ptr(pos),
                Arg::Ptr(sel),
                Arg::U32(ratio as u32),
                Arg::U32(ntop as u32),
                Arg::Ptr(pp),
                Arg::U32(nh as u32),
                Arg::U32(maxch as u32),
                Arg::U32(Q4_CHUNK as u32),
                Arg::Ptr(gate),
                Arg::U32(a.gate_stride as u32),
                Arg::Ptr(out),
            ],
        )
    }
}
