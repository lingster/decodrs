//! [`Qwen4Ops::q4_attention`](crate::q4::Qwen4Ops) on the NVIDIA backend,
//! one launch (`kernels/q4_attn.ptx`): a CTA per (records of a row's key
//! list, row, KV head, part of its query heads) writes partial-softmax
//! records; the row's last CTA (a counter) merges them in record order and
//! applies the gate.
//!
//! A row's list is dense (`0..=p`) or gathered (the selected pools' positions
//! and the tail); a record covers a fixed block of [`Q4_CHUNK`] entries of
//! that list (its softmax restarted), so a row's bits depend on its query,
//! its list and the cache only. How many consecutive records one CTA
//! computes (`span`) is a choice per call that changes no bits.

use super::q4_attn::{shape, Q4_GROUPS, Q4_HD};
use super::{Arg, NvBackend};
use crate::q4::Q4Attn;
use crate::Result;

/// Key-list entries per record (the kernel's `SUB`).
pub const Q4_CHUNK: usize = 128;

/// Records per CTA: `DECODRS_Q4_SPAN`, else 1 (measured: the time of a CTA
/// grows with its records at every tested row count).
fn span() -> usize {
    std::env::var("DECODRS_Q4_SPAN").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
}
/// Counters of the CTAs done per (row, KV head, head part).
const Q4_COUNTERS: usize = 1 << 16;
/// f32 per record: m, l, padding, acc[256].
const Q4_REC: usize = Q4_HD + 4;

impl NvBackend {
    pub(crate) fn q4_attention_nv(&mut self, a: &Q4Attn) -> Result<()> {
        const W: &str = "q4_attention";
        let (nr, nh, nkv) = (a.rows.n_rows, a.n_head, a.n_head_kv);
        let group = if nkv > 0 && nh % nkv == 0 { nh / nkv } else { 0 };
        // the heads per CTA: a kernel's G dividing the group; 6 of the
        // model's 12 (measured faster than 12 at 1-16 decode rows: half the
        // serial work and registers per CTA); DECODRS_Q4_HEADS overrides
        let fits: Vec<(usize, &'static str)> = Q4_GROUPS.iter().copied().filter(|g| group > 0 && group % g.0 == 0).collect();
        if fits.is_empty() || a.hd != Q4_HD {
            return Err(shape(W, format!("the kernels serve head dim {Q4_HD} and query heads per KV head in multiples of {:?} (got {}, {nh} / {nkv})", Q4_GROUPS.map(|g| g.0), a.hd)));
        }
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
        let sp = span().max(1);
        let want = std::env::var("DECODRS_Q4_HEADS").ok().and_then(|v| v.parse::<usize>().ok());
        let (g, entry) = match want {
            Some(w) => *fits.iter().find(|f| f.0 == w).unwrap_or(&fits[0]),
            None => *fits.iter().find(|f| f.0 == 6).unwrap_or(&fits[0]),
        };
        let hs = group / g;
        if nr * nkv * hs > Q4_COUNTERS {
            return Err(shape(W, format!("{nr} rows is too many")));
        }
        // counters kept zeroed between calls (the last CTA of each resets its own)
        let fresh = self.scratch.get("q4_attn_cnt").is_none();
        let cb = self.scratch("q4_attn_cnt", Q4_COUNTERS * 4)?;
        if fresh {
            crate::Backend::zero(self, cb.into(), Q4_COUNTERS * 4)?;
        }
        let cnt = self.ptr(cb.into(), Q4_COUNTERS * 4)?;
        self.launch(
            entry,
            (maxch.div_ceil(sp) as u32, (nr * nkv * hs) as u32),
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
                Arg::U32(sp as u32),
                Arg::U32(hs as u32),
                Arg::Ptr(cnt),
                Arg::Ptr(gate),
                Arg::U32(a.gate_stride as u32),
                Arg::Ptr(out),
            ],
        )
    }
}
